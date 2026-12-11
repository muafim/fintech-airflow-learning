#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Keep Codespaces' default Linux image to preserve the free storage allowance.
# Choose a supported Python version already on the Codespace.
PYTHON_CMD=""
for cmd in python3.12 python3.13 python3.11 python3.14 python3; do
  if command -v "$cmd" >/dev/null 2>&1; then
    version=$("$cmd" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    case "$version" in 3.11|3.12|3.13|3.14) PYTHON_CMD="$cmd"; break;; esac
  fi
done
if [[ -z "$PYTHON_CMD" ]]; then
  echo 'Could not find Python 3.11–3.14. Use a supported Python in Codespaces.' >&2
  exit 1
fi

"$PYTHON_CMD" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
AIRFLOW_VERSION="3.4.0"
PYVER="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYVER}.txt"
python -m pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINT_URL}"

echo 'Airflow installed. Next: source scripts/use_airflow.sh && airflow standalone'
