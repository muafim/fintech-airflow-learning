
"""FastAPI Model Serving for Synthetic Fraud Detection."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
import logging
import sys

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))

from ml_pipeline_logic import (
    FEATURE_COLUMNS,
    MODEL_VERSION,
    feature_rows,
    model_path,
)

logger = logging.getLogger(__name__)

# This variable is required by tests/test_api.py
app = FastAPI(
    title="Fintech Fraud Scoring API",
    description="ML inference using synthetic transaction data",
    version="0.1.0",
)


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=64)
    amount: int = Field(ge=0)
    failed_login_24h: int = Field(ge=0)
    device_new: Literal[0, 1]


class PredictionOutput(BaseModel):
    transaction_id: str
    model_version: str
    risk_score: float
    risk_level: Literal["HIGH", "LOW"]


class BatchInput(BaseModel):
    transactions: list[TransactionInput] = Field(
        min_length=1,
        max_length=100,
    )


@lru_cache(maxsize=1)
def load_model():
    path = model_path()

    if not path.exists():
        raise FileNotFoundError(
            "Model artifact not found"
        )

    # Never load untrusted joblib artifacts.
    artifact = joblib.load(path)

    if (
        artifact.get("model_version") != MODEL_VERSION
        or artifact.get("feature_columns") != FEATURE_COLUMNS
    ):
        raise ValueError("Model version or schema mismatch")

    return artifact


def require_model():
    try:
        return load_model()
    except Exception:
        logger.exception("Model loading failed")
        raise HTTPException(
            status_code=503,
            detail="Model is not ready",
        ) from None


def run_inference(
    transactions: list[TransactionInput],
) -> list[PredictionOutput]:

    artifact = require_model()

    rows = [
        transaction.model_dump()
        for transaction in transactions
    ]

    features = feature_rows(rows)

    probabilities = artifact["model"].predict_proba(
        features
    )[:, 1]

    threshold = float(artifact["threshold"])

    predictions = []

    for transaction, probability in zip(
        transactions, probabilities, strict=True
    ):
        score = float(probability)

        predictions.append(
            PredictionOutput(
                transaction_id=transaction.transaction_id,
                model_version=MODEL_VERSION,
                risk_score=round(score, 5),
                risk_level=(
                    "HIGH" if score >= threshold else "LOW"
                ),
            )
        )

    return predictions


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/ready")
def ready():
    artifact = require_model()

    return {
        "status": "ready",
        "model_version": artifact["model_version"],
    }


@app.get("/model/info")
def model_info():
    artifact = require_model()

    return {
        "model_version": artifact["model_version"],
        "threshold": artifact["threshold"],
        "feature_columns": artifact["feature_columns"],
    }


@app.post(
    "/predict",
    response_model=PredictionOutput,
)
def predict(transaction: TransactionInput):
    return run_inference([transaction])[0]


@app.post("/predict/batch")
def predict_batch(batch: BatchInput):

    ids = [
        transaction.transaction_id
        for transaction in batch.transactions
    ]

    if len(ids) != len(set(ids)):
        raise HTTPException(
            status_code=422,
            detail="Duplicate transaction_id",
        )

    predictions = run_inference(
        batch.transactions
    )

    return {
        "count": len(predictions),
        "predictions": predictions,
    }


@app.get("/")
def home():
    return {
        "message": "Fintech Fraud Scoring API is running",
        "documentation": "/docs",
        "health": "/health",
        "model_version": MODEL_VERSION
    }


@app.get("/version")
def get_version():
    return {
        "api_version": "v2",
        "model_version": MODEL_VERSION,
        "service": "fintech-fraud-api",
    }
