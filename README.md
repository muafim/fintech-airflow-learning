# Fintech Daily Fraud Pipeline — Airflow 3 on GitHub Codespaces (Free Starter)

This project uses **synthetic data** and a **deterministic rules-based score** (not a trained ML model). You can build and demonstrate an Airflow DAG entirely in the browser, with no local Airflow installation and no external database.

## Architecture

```
Extract synthetic transactions
    -> Validate data quality
    -> Generate features
    -> Calculate risk scores
    -> Publish idempotently to SQLite
    -> Verify row count and write JSON report
```

DAG ID: `fintech_daily_fraud_demo`.

### 1. Create a GitHub repository and launch Codespaces

1. Make a new **public** repository `fintech-airflow-learning` (public is relevant for free standard GitHub Actions runners). **Do not upload private or employer data.**
2. Select `Code > Codespaces > Create codespace on main` (choose 2-core if available).
3. In VS Code web, drag the provided ZIP file from your computer into the file explorer (or use Upload); open a terminal, then run:

```bash
unzip -o fintech-airflow-cloud-starter.zip
rm fintech-airflow-cloud-starter.zip
ls -la
```

Ensure `dags/`, `scripts/`, `.github/`, and `tests/` exist at repository root. If the files are nested in an extra folder, move them to the repo root.

### 2. Install Apache Airflow on the CLOUD (not your laptop)

```bash
bash scripts/install_airflow.sh
source scripts/use_airflow.sh
python -m unittest discover -s tests -v
```

The setup script selects an installed supported Python version, creates `.venv`, and installs Apache Airflow **3.4.0** with its official dependency constraints. Initial download and install may take some time.

### 3. Start Airflow's web UI

```bash
source scripts/use_airflow.sh
airflow standalone
```

On the first start, Airflow prints credentials including the generated `admin` password. **Never commit or post the password.**

In GitHub Codespaces choose the `PORTS` tab, find port **8080**, set visibility to **Private**, then open the forwarded URL (browser). Log in with `admin` and the generated password.

Look for `fintech_daily_fraud_demo`. If paused, unpause; select Trigger DAG. Its six tasks should complete successfully.

Airflow `standalone` is only for development, not production. Codespaces automatically stops when idle; the Airflow scheduler is NOT continuously online.

### 4. Examine the result

Open a *second terminal* in your Codespace (leave Airflow running in the first):

```bash
source scripts/use_airflow.sh
python scripts/show_results.py
```

Output files:

* `data/fraud_predictions.sqlite` — SQLite data, primary key `(partition_date, transaction_id, model_version)`.
* `reports/YYYY-MM-DD.json` — verification result.

This is a learning demo: no external payment API and no actual fraud classifier.

### 5. Observe validation failures (hands-on exercise)

Stop the Airflow terminal with `Ctrl+C`; restart it with:

```bash
source scripts/use_airflow.sh
export INJECT_BAD_DATA=duplicate
airflow standalone
```

Manually trigger a new run with a different logical date or from UI. The `validate_data_quality` task should fail due to duplicate transaction IDs. Repeat with `INJECT_BAD_DATA=negative` to test invalid amounts, or clear the variable:

```bash
unset INJECT_BAD_DATA
```

Restart `airflow standalone` after changing the variable. Airflow's DAG is intentionally simple and uses XCom only for a handful of synthetic records. Large real datasets should instead reside in object storage or a database and XCom should carry only references.

### 6. Test historical runs and idempotency

From a second terminal:

```bash
source scripts/use_airflow.sh
airflow dags list
airflow dags test fintech_daily_fraud_demo 2026-12-10
python scripts/show_results.py
```

For a `CronDataIntervalTimetable`, a logical date of Dec 10 can correspond to the previous scheduled daily interval, depending on the test run's inferred interval. Inspect the resulting partition in logs/report. Re-run the **same** command and check that the number of rows for a partition stays constant, thanks to atomic SQLite upsert.

### 7. Save your work to GitHub

```bash
git add .
git commit -m "Add Airflow fintech fraud batch demo"
git push
```

`.venv`, Airflow metadata, outputs, and credentials are ignored by `.gitignore`.

### 8. Optional: run in GitHub Actions even when Codespaces is off

After the repository is pushed, go to **Actions > Daily Airflow Batch Demo > Run workflow**. The workflow installs Airflow on a fresh runner, executes unit tests, then executes the actual DAG via `airflow dags test`. Download its output from the **Artifacts** section of the completed run.

It also has a daily UTC schedule, currently **01:17 UTC ≈ 08:17 WIB**. The schedule triggers a new ephemeral GitHub runner, NOT an always-on Airflow scheduler or UI. GitHub can delay or omit schedule runs and may disable scheduled workflows after 60 days of inactivity in a public repo. Artifacts are temporary. GitHub-hosted standard runners for public repos are free at the time of writing; check current policies and avoid storing sensitive data.

### Troubleshooting

- **`bash: airflow: command not found`** → run `source scripts/use_airflow.sh` in that terminal.
- **DAG missing** → check `AIRFLOW__CORE__DAGS_FOLDER`, `airflow dags list`, and DAG processor errors.
- **Port 8080 missing** → check that `airflow standalone` shows ready status; inspect Codespaces `PORTS` tab.
- **Wrong password** → read the *first-run Airflow terminal output*; do not paste secrets to tickets/screenshots.
- **`No such table`** → run `airflow db migrate` for CLI-only test environments, or start `airflow standalone`.
- **Codespaces stops** → this is expected under idle timeout; reopen and re-run Airflow.
- **Actions job fails** → inspect each step log. A fresh runner does not retain SQLite state from previous runs.

## Production limitations

Not a production platform. No high availability, remote secret manager, dedicated metadata DB, real data integrations, monitoring stack, or distributed worker executor. SQLite is suitable only for learning and small local demo writes. For real financial systems, use secure durable data stores and correctly scoped access controls.

## Sources

- Airflow 3.4 quick start: https://airflow.apache.org/docs/apache-airflow/stable/start.html
- Airflow TaskFlow API: https://airflow.apache.org/docs/apache-airflow/stable/tutorial/taskflow.html
- GitHub Codespaces usage: https://docs.github.com/en/billing/concepts/product-billing/github-codespaces
- GitHub Actions schedule: https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows
