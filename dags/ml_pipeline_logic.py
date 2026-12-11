
"""Synthetic fintech ML training and inference utilities.

Educational example only, not a real fraud detection model.
"""

from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import tempfile

from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from pipeline_logic import (
    db_path,
    generate_features,
    generate_transactions,
    project_root,
)

MODEL_VERSION = "logreg_synth_v1"

FEATURE_COLUMNS = [
    "amount_million",
    "failed_login_24h",
    "device_new",
    "high_velocity_login",
    "large_amount_new_device",
]


def training_data_path() -> Path:
    path = project_root() / "data" / "ml_training_history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def model_path() -> Path:
    path = project_root() / "models" / f"{MODEL_VERSION}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def label_probability(row: dict) -> float:
    """Synthetic ground-truth generator, not an ML feature."""

    amount_m = row["amount"] / 1_000_000

    raw = (
        -5.2
        + 0.42 * row["failed_login_24h"]
        + 0.65 * row["device_new"]
        + 0.65 * int(amount_m >= 1)
        + 0.45 * int(
            row["failed_login_24h"] >= 4
            and row["device_new"]
        )
    )

    return 1 / (1 + math.exp(-raw))


def prepare_training_dataset(n_per_day: int = 150) -> str:
    """Generate reproducible labeled historical transactions."""

    if os.environ.get("INJECT_BAD_DATA", "").strip():
        raise RuntimeError(
            "Unset INJECT_BAD_DATA before generating training data"
        )

    path = training_data_path()

    start = date(2026, 8, 1)
    end = date(2026, 11, 30)

    with path.open("w", encoding="utf-8") as file:
        current = start

        while current <= end:
            day = current.isoformat()

            rows = generate_transactions(
                day,
                n=n_per_day,
            )

            label_rng = random.Random(
                int(day.replace("-", "")) + 917_261
            )

            for row in rows:
                fraud_label = int(
                    label_rng.random() < label_probability(row)
                )

                item = {
                    **row,
                    "event_date": day,
                    "is_fraud": fraud_label,
                }

                file.write(
                    json.dumps(item, separators=(",", ":")) + "\n"
                )

            current += timedelta(days=1)

    return str(path)


def feature_rows(rows: list[dict]) -> list[list[float]]:
    """Shared feature engineering for training and scoring."""

    features = generate_features(rows)

    return [
        [
            float(row["amount_million"]),
            float(row["failed_login_24h"]),
            float(row["device_new"]),
            float(row["high_velocity_login"]),
            float(
                row["amount_million"] >= 1
                and row["device_new"] == 1
            ),
        ]
        for row in features
    ]


def train_and_save_model(
    dataset_path: str | None = None,
) -> dict:

    import joblib
    import sklearn

    from sklearn.linear_model import LogisticRegression

    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
        precision_score,
        recall_score,
        fbeta_score,
    )

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    source = (
        Path(dataset_path)
        if dataset_path
        else training_data_path()
    )

    if not source.is_file():
        raise FileNotFoundError(
            "Dataset missing. Run prepare_training_dataset first."
        )

    splits = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }

    with source.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            day = row["event_date"]

            if day < "2026-11-01":
                segment = "train"
            elif day <= "2026-11-15":
                segment = "val"
            elif day <= "2026-11-30":
                segment = "test"
            else:
                raise ValueError(
                    f"Unexpected future training date: {day}"
                )

            x, y = splits[segment]

            x.extend(feature_rows([row]))
            y.append(int(row["is_fraud"]))

    for name, (_, labels) in splits.items():
        if len(set(labels)) != 2:
            raise ValueError(
                f"Both classes required in {name} split"
            )

    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]
    test_x, test_y = splits["test"]

    # Scaling is fitted only on training data.
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=350,
            random_state=42,
        ),
    )

    classifier.fit(train_x, train_y)

    # Select threshold using validation data only.
    val_proba = classifier.predict_proba(val_x)[:, 1]

    candidates = [
        i / 100
        for i in range(2, 71, 2)
    ]

    threshold = max(
        candidates,
        key=lambda t: fbeta_score(
            val_y,
            val_proba >= t,
            beta=2,
            zero_division=0,
        ),
    )

    # Evaluate untouched test data.
    test_proba = classifier.predict_proba(test_x)[:, 1]
    test_preds = test_proba >= threshold

    metrics = {
        "model_version": MODEL_VERSION,
        "sklearn_version": sklearn.__version__,
        "training_end": "2026-10-31",
        "validation_end": "2026-11-15",
        "test_end": "2026-11-30",
        "n_train": len(train_y),
        "n_val": len(val_y),
        "n_test": len(test_y),
        "train_prevalence": round(
            sum(train_y) / len(train_y), 5
        ),
        "test_prevalence": round(
            sum(test_y) / len(test_y), 5
        ),
        "average_precision": round(
            float(
                average_precision_score(
                    test_y, test_proba
                )
            ), 4
        ),
        "roc_auc": round(
            float(roc_auc_score(test_y, test_proba)), 4
        ),
        "precision_at_threshold": round(
            float(
                precision_score(
                    test_y, test_preds,
                    zero_division=0,
                )
            ), 4
        ),
        "recall_at_threshold": round(
            float(
                recall_score(
                    test_y, test_preds,
                    zero_division=0,
                )
            ), 4
        ),
        "f2_at_threshold": round(
            float(
                fbeta_score(
                    test_y, test_preds,
                    beta=2,
                    zero_division=0,
                )
            ), 4
        ),
        "threshold_from_validation": threshold,
        "note": (
            "Synthetic labels only; not evidence of "
            "real-world fraud performance."
        ),
    }

    artifact = {
        "model": classifier,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": threshold,
        "model_version": MODEL_VERSION,
        "training_end": "2026-10-31",
        "metrics": metrics,
    }

    destination = model_path()

    # Avoid leaving a partially written model file.
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        suffix=".joblib",
        delete=False,
    ) as temp:
        tmp_name = temp.name

    try:
        joblib.dump(artifact, tmp_name)
        os.replace(tmp_name, destination)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    reports = project_root() / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    (reports / "ml_training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    return metrics


def predict_with_model(
    rows: list[dict],
    partition: str,
) -> list[dict]:

    import joblib

    if date.fromisoformat(partition) <= date(2026, 11, 30):
        raise ValueError(
            "Model may only score dates after Nov 2026."
        )

    artifact_file = model_path()

    if not artifact_file.exists():
        raise FileNotFoundError(
            "No trained model. Run fintech_ml_training_demo first."
        )

    # Only load model artifacts produced by your trusted code.
    artifact = joblib.load(artifact_file)

    if (
        artifact["model_version"] != MODEL_VERSION
        or artifact["feature_columns"] != FEATURE_COLUMNS
    ):
        raise ValueError(
            "Unexpected model version or feature schema"
        )

    x = feature_rows(rows)

    probabilities = artifact["model"].predict_proba(x)[:, 1]
    threshold = float(artifact["threshold"])

    return [
        {
            "transaction_id": row["transaction_id"],
            "risk_score": round(float(prob), 5),
            "risk_level": (
                "HIGH" if prob >= threshold else "LOW"
            ),
        }
        for row, prob in zip(
            rows, probabilities, strict=True
        )
    ]


def publish_ml_predictions(
    partition: str,
    scores: list[dict],
) -> dict:

    if (
        not scores
        or len({r["transaction_id"] for r in scores})
        != len(scores)
    ):
        raise ValueError(
            "Scoring output empty or has duplicate transaction IDs"
        )

    with closing(sqlite3.connect(db_path())) as connection:
        with connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS fraud_predictions (
                    partition_date TEXT NOT NULL,
                    transaction_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    PRIMARY KEY (
                        partition_date,
                        transaction_id,
                        model_version
                    )
                )
            """)

            connection.executemany("""
                INSERT INTO fraud_predictions (
                    partition_date,
                    transaction_id,
                    model_version,
                    risk_score,
                    risk_level
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (
                    partition_date,
                    transaction_id,
                    model_version
                )
                DO UPDATE SET
                    risk_score=excluded.risk_score,
                    risk_level=excluded.risk_level
            """, [
                (
                    partition,
                    item["transaction_id"],
                    MODEL_VERSION,
                    item["risk_score"],
                    item["risk_level"],
                )
                for item in scores
            ])

            count = connection.execute("""
                SELECT COUNT(*)
                FROM fraud_predictions
                WHERE partition_date = ?
                  AND model_version = ?
            """, (partition, MODEL_VERSION)).fetchone()[0]

    return {
        "partition": partition,
        "model_version": MODEL_VERSION,
        "expected_rows": len(scores),
        "database_rows": count,
    }


def verify_ml_output(result: dict) -> dict:

    if result["expected_rows"] != result["database_rows"]:
        raise AssertionError(
            f"Count mismatch: {result}"
        )

    report = {
        "status": "success",
        **result,
    }

    folder = project_root() / "reports"
    folder.mkdir(parents=True, exist_ok=True)

    filename = (
        f"ml_{result['partition']}_{MODEL_VERSION}.json"
    )

    (folder / filename).write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    return report
