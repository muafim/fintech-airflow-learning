
"""Tests for ML feature, training, inference, and idempotency."""

import os
import sqlite3
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))

from pipeline_logic import (
    generate_transactions,
    validate_transactions,
)

from ml_pipeline_logic import (
    MODEL_VERSION,
    feature_rows,
    prepare_training_dataset,
    train_and_save_model,
    predict_with_model,
    publish_ml_predictions,
    verify_ml_output,
)


class TestMLPipeline(unittest.TestCase):

    def test_feature_vector(self):

        rows = [{
            "transaction_id": "T1",
            "user_id": "U1",
            "amount": 1_200_000,
            "failed_login_24h": 4,
            "device_new": 1,
        }]

        self.assertEqual(
            feature_rows(rows),
            [[1.2, 4.0, 1.0, 1.0, 1.0]],
        )

    def test_missing_model_fails_closed(self):

        with tempfile.TemporaryDirectory() as root:

            with patch.dict(
                os.environ,
                {"PROJECT_ROOT": root},
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError,
                    "No trained model",
                ):
                    predict_with_model(
                        generate_transactions("2026-12-10"),
                        "2026-12-10",
                    )

    def test_training_and_idempotent_scoring(self):

        with tempfile.TemporaryDirectory() as root:

            with patch.dict(
                os.environ,
                {
                    "PROJECT_ROOT": root,
                    "INJECT_BAD_DATA": "",
                },
            ):

                dataset = prepare_training_dataset(
                    n_per_day=75
                )

                metrics = train_and_save_model(dataset)

                self.assertEqual(
                    metrics["model_version"],
                    MODEL_VERSION,
                )

                self.assertTrue(
                    0 <= metrics["average_precision"] <= 1
                )

                self.assertTrue(
                    0 < metrics["threshold_from_validation"] < 1
                )

                partition = "2026-12-10"

                rows = validate_transactions(
                    generate_transactions(partition)
                )

                scores = predict_with_model(
                    rows, partition
                )

                self.assertEqual(len(scores), 24)

                self.assertTrue(
                    all(
                        0 <= row["risk_score"] <= 1
                        for row in scores
                    )
                )

                first = publish_ml_predictions(
                    partition, scores
                )

                second = publish_ml_predictions(
                    partition, scores
                )

                self.assertEqual(
                    first["database_rows"], 24
                )

                self.assertEqual(
                    second["database_rows"], 24
                )

                report = verify_ml_output(second)

                self.assertEqual(
                    report["status"], "success"
                )

                db_file = (
                    Path(root)
                    / "data"
                    / "fraud_predictions.sqlite"
                )

                with sqlite3.connect(db_file) as db:

                    count = db.execute(
                        """
                        SELECT COUNT(*)
                        FROM fraud_predictions
                        WHERE model_version=?
                        """,
                        (MODEL_VERSION,),
                    ).fetchone()[0]

                self.assertEqual(count, 24)


if __name__ == "__main__":
    unittest.main()
