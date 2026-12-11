
"""Airflow DAG for fraud scoring using trained ML model."""

from datetime import timedelta

import pendulum

from airflow.sdk import (
    dag,
    task,
    get_current_context,
)

from pipeline_logic import (
    generate_transactions,
    validate_transactions,
)

from ml_pipeline_logic import (
    predict_with_model,
    publish_ml_predictions,
    verify_ml_output,
)


@dag(
    dag_id="fintech_ml_fraud_demo",
    start_date=pendulum.datetime(
        2026, 12, 1, tz="Asia/Jakarta"
    ),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["fintech", "ml", "scoring"],
    description="Batch fraud scoring with trained ML model",
)
def fintech_ml_fraud_demo():

    @task(
        retries=2,
        retry_delay=timedelta(minutes=1),
    )
    def extract_transactions() -> dict:

        context = get_current_context()

        partition = (
            context["logical_date"]
            .in_timezone("Asia/Jakarta")
            .to_date_string()
        )

        rows = generate_transactions(partition)

        print(
            f"Extracted {len(rows)} transactions "
            f"for {partition}"
        )

        return {
            "partition": partition,
            "rows": rows,
        }

    @task(retries=0)
    def validate_data_quality(payload: dict) -> dict:

        validate_transactions(payload["rows"])

        print("Data quality validation passed")

        return payload

    @task(retries=0)
    def calculate_ml_score(payload: dict) -> dict:

        scores = predict_with_model(
            rows=payload["rows"],
            partition=payload["partition"],
        )

        return {
            "partition": payload["partition"],
            "scores": scores,
        }

    @task(
        retries=2,
        retry_delay=timedelta(minutes=1),
    )
    def publish_to_database(payload: dict) -> dict:

        return publish_ml_predictions(
            partition=payload["partition"],
            scores=payload["scores"],
        )

    @task
    def verify_output(payload: dict) -> dict:

        report = verify_ml_output(payload)

        print("ML SCORING SUCCESS:", report)

        return report

    extracted = extract_transactions()

    validated = validate_data_quality(extracted)

    scored = calculate_ml_score(validated)

    published = publish_to_database(scored)

    verify_output(published)


fintech_ml_fraud_demo()
