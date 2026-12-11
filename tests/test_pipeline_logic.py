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
    generate_transactions, validate_transactions, generate_features,
    score_transactions, publish_predictions, verify_and_report,
)


class TestPipeline(unittest.TestCase):
    def test_reproducible_transactions(self):
        self.assertEqual(generate_transactions("2026-12-09"), generate_transactions("2026-12-09"))

    def test_bad_data_rejected(self):
        with patch.dict(os.environ, {"INJECT_BAD_DATA": "duplicate"}):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                validate_transactions(generate_transactions("2026-12-09"))
        with patch.dict(os.environ, {"INJECT_BAD_DATA": "negative"}):
            with self.assertRaisesRegex(ValueError, "Invalid amount"):
                validate_transactions(generate_transactions("2026-12-09"))

    def test_retry_safe_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"PROJECT_ROOT": tmp}):
                date = "2026-12-09"
                original = validate_transactions(generate_transactions(date))
                scored = score_transactions(generate_features(original))
                first = publish_predictions(date, scored)
                second = publish_predictions(date, scored)
                self.assertEqual(first["database_rows"], len(original))
                self.assertEqual(second["database_rows"], len(original))
                report = verify_and_report(second)
                self.assertEqual(report["status"], "success")
                with sqlite3.connect(Path(tmp) / "data" / "fraud_predictions.sqlite") as conn:
                    count = conn.execute("SELECT COUNT(*) FROM fraud_predictions").fetchone()[0]
                self.assertEqual(count, len(original))


if __name__ == "__main__":
    unittest.main()
