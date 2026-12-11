"""Airflow 3 DAG: a synthetic, retry-safe daily fraud batch pipeline."""

from datetime import timedelta
import pendulum
from airflow.sdk import dag, task, get_current_context, CronDataIntervalTimetable

from pipeline_logic import (
    generate_transactions,
    validate_transactions,
    generate_features,
    score_transactions,
    publish_predictions,
    verify_and_report,
)


@dag(
    dag_id="fintech_daily_fraud_demo",
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Jakarta"),
    schedule=CronDataIntervalTimetable("0 0 * * *", timezone="Asia/Jakarta"),
    catchup=False,
    max_active_runs=1,
    tags=["fintech", "learning", "airflow-3"],
    description="Synthetic fintech fraud pipeline with validation and idempotent writes",
)
def fintech_daily_fraud_demo():

    @task(retries=2, retry_delay=timedelta(minutes=1))
    def extract_transactions() -> dict:
        context = get_current_context()
        # Date partition is the START of the scheduled daily data interval.
        partition = context["data_interval_start"].in_timezone("Asia/Jakarta").to_date_string()
        rows = generate_transactions(partition)
        print(f"Extracted {len(rows)} rows for {partition}")
        return {"partition": partition, "rows": rows}

    @task(retries=0)
    def validate_data_quality(payload: dict) -> dict:
        payload["rows"] = validate_transactions(payload["rows"])
        print("Data validation passed")
        return payload

    @task
    def build_features(payload: dict) -> dict:
        return {"partition": payload["partition"], "features": generate_features(payload["rows"])}

    @task
    def calculate_risk(payload: dict) -> dict:
        return {"partition": payload["partition"], "scores": score_transactions(payload["features"])}

    @task(retries=2, retry_delay=timedelta(minutes=1))
    def publish_to_database(payload: dict) -> dict:
        return publish_predictions(payload["partition"], payload["scores"])

    @task
    def verify_output(payload: dict) -> dict:
        report = verify_and_report(payload)
        print("PIPELINE SUCCESS:", report)
        return report

    extracted = extract_transactions()
    valid = validate_data_quality(extracted)
    features = build_features(valid)
    scored = calculate_risk(features)
    published = publish_to_database(scored)
    verify_output(published)


fintech_daily_fraud_demo()
