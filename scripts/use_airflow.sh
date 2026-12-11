#!/usr/bin/env bash
# Usage: source scripts/use_airflow.sh
source .venv/bin/activate
export AIRFLOW_HOME="$PWD/.airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PROJECT_ROOT="$PWD"
export PYTHONPATH="$PWD/dags${PYTHONPATH:+:$PYTHONPATH}"
export AIRFLOW__API__HOST="0.0.0.0"
echo "AIRFLOW_HOME=$AIRFLOW_HOME"
