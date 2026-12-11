"""Pure Python logic for a synthetic fintech fraud-scoring pipeline.

No real customers, payments or production ML model are used.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
from pathlib import Path

MODEL_VERSION = "rules_v1"


def project_root() -> Path:
    return Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()


def generate_transactions(partition: str, n: int = 24) -> list[dict]:
    """Reproducible synthetic input for an Airflow data partition."""
    rng = random.Random(int(partition.replace("-", "")))
    result = []
    for idx in range(n):
        result.append(
            {
                "transaction_id": f"TX-{partition}-{idx:04d}",
                "user_id": f"USER-{rng.randint(1, 8):03d}",
                "amount": rng.randint(10, 2500) * 1000,
                "failed_login_24h": rng.randint(0, 6),
                "device_new": rng.randint(0, 1),
            }
        )
    injection = os.environ.get("INJECT_BAD_DATA", "").strip().lower()
    if injection == "duplicate":
        result[-1]["transaction_id"] = result[0]["transaction_id"]
    elif injection == "negative":
        result[-1]["amount"] = -5000
    return result


def validate_transactions(rows: list[dict]) -> list[dict]:
    if not rows:
        raise ValueError("No transaction rows")
    seen = set()
    for row in rows:
        txid = row.get("transaction_id")
        if not isinstance(txid, str) or not txid:
            raise ValueError("Missing transaction_id")
        if txid in seen:
            raise ValueError(f"Duplicate transaction_id: {txid}")
        seen.add(txid)
        if type(row.get("amount")) is not int or row["amount"] < 0:
            raise ValueError(f"Invalid amount for {txid}")
        if type(row.get("failed_login_24h")) is not int or row["failed_login_24h"] < 0:
            raise ValueError(f"Invalid failed_login_24h for {txid}")
        if row.get("device_new") not in (0, 1):
            raise ValueError(f"Invalid device_new for {txid}")
    return rows


def generate_features(rows: list[dict]) -> list[dict]:
    return [
        {
            **row,
            "amount_million": row["amount"] / 1_000_000,
            "high_velocity_login": int(row["failed_login_24h"] >= 3),
        }
        for row in rows
    ]


def score_transactions(features: list[dict]) -> list[dict]:
    """Simple deterministic risk *rule*; NOT a trained ML classifier."""
    outputs = []
    for r in features:
        score = min(
            0.99,
            0.05
            + 0.23 * (r["amount_million"] >= 1.0)
            + 0.42 * r["high_velocity_login"]
            + 0.16 * r["device_new"],
        )
        outputs.append(
            {
                "transaction_id": r["transaction_id"],
                "risk_score": round(float(score), 2),
                "risk_level": "HIGH" if score >= 0.65 else "LOW",
            }
        )
    return outputs


def db_path() -> Path:
    path = project_root() / "data" / "fraud_predictions.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def publish_predictions(partition: str, scores: list[dict]) -> dict:
    """Atomic SQLite upsert. Safe to retry for the same partition+model version."""
    with sqlite3.connect(db_path()) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS fraud_predictions (
                partition_date TEXT NOT NULL,
                transaction_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                PRIMARY KEY (partition_date, transaction_id, model_version)
            )
            """
        )
        con.executemany(
            """
            INSERT INTO fraud_predictions
              (partition_date, transaction_id, model_version, risk_score, risk_level)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(partition_date, transaction_id, model_version)
            DO UPDATE SET
              risk_score=excluded.risk_score,
              risk_level=excluded.risk_level
            """,
            [
                (
                    partition,
                    r["transaction_id"],
                    MODEL_VERSION,
                    r["risk_score"],
                    r["risk_level"],
                )
                for r in scores
            ],
        )
        count = con.execute(
            "SELECT COUNT(*) FROM fraud_predictions WHERE partition_date=? AND model_version=?",
            (partition, MODEL_VERSION),
        ).fetchone()[0]
    return {"partition": partition, "expected_rows": len(scores), "database_rows": count}


def verify_and_report(published: dict) -> dict:
    if published["database_rows"] != published["expected_rows"]:
        raise AssertionError(f"Row count mismatch: {published}")
    report = {"status": "success", "model_version": MODEL_VERSION, **published}
    folder = project_root() / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{published['partition']}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
