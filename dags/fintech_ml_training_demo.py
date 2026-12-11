
"""Airflow DAG for synthetic ML model training."""

import pendulum

from airflow.sdk import dag, task

from ml_pipeline_logic import (
    prepare_training_dataset,
    train_and_save_model,
)


@dag(
    dag_id="fintech_ml_training_demo",
    start_date=pendulum.datetime(
        2026, 12, 1, tz="Asia/Jakarta"
    ),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["fintech", "ml", "training"],
    description="Train a synthetic fraud classification model",
)
def fintech_ml_training_demo():

    @task
    def create_historical_dataset() -> str:
        path = prepare_training_dataset()

        print("Training dataset created:", path)

        return path

    @task(retries=0)
    def fit_evaluate_and_save(dataset: str) -> dict:

        metrics = train_and_save_model(dataset)

        print("ML TRAINING METRICS:", metrics)

        return metrics

    dataset = create_historical_dataset()

    fit_evaluate_and_save(dataset)


fintech_ml_training_demo()
