
import os
import tempfile
import unittest

from unittest.mock import patch
from fastapi.testclient import TestClient

from api.main import app, load_model

from ml_pipeline_logic import (
    prepare_training_dataset,
    train_and_save_model,
)


class TestFraudAPI(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

        self.env = patch.dict(
            os.environ,
            {
                "PROJECT_ROOT": self.temp.name,
                "INJECT_BAD_DATA": "",
            },
        )

        self.env.start()
        load_model.cache_clear()

        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        load_model.cache_clear()
        self.env.stop()
        self.temp.cleanup()

    def test_liveness_and_missing_model(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["status"], "alive"
        )

        response = self.client.get("/ready")
        self.assertEqual(response.status_code, 503)

    def test_invalid_request(self):
        payload = {
            "transaction_id": "TX001",
            "amount": -1000,
            "failed_login_24h": 0,
            "device_new": 0,
        }

        response = self.client.post(
            "/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_prediction_and_batch(self):

        dataset = prepare_training_dataset(
            n_per_day=30
        )

        train_and_save_model(dataset)

        transaction = {
            "transaction_id": "TX001",
            "amount": 1500000,
            "failed_login_24h": 4,
            "device_new": 1,
        }

        ready = self.client.get("/ready")
        self.assertEqual(ready.status_code, 200)

        response = self.client.post(
            "/predict",
            json=transaction,
        )

        self.assertEqual(
            response.status_code, 200,
            response.text,
        )

        result = response.json()

        self.assertEqual(
            result["model_version"],
            "logreg_synth_v1",
        )

        self.assertTrue(
            0 <= result["risk_score"] <= 1
        )

        second = {
            **transaction,
            "transaction_id": "TX002",
            "amount": 50000,
        }

        response = self.client.post(
            "/predict/batch",
            json={
                "transactions": [
                    transaction,
                    second,
                ]
            },
        )

        self.assertEqual(
            response.status_code, 200,
            response.text,
        )

        self.assertEqual(
            response.json()["count"], 2
        )

        duplicate = self.client.post(
            "/predict/batch",
            json={
                "transactions": [
                    transaction,
                    transaction,
                ]
            },
        )

        self.assertEqual(
            duplicate.status_code, 422
        )


if __name__ == "__main__":
    unittest.main()
