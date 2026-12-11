import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "fraud_predictions.sqlite"
if not path.exists():
    raise SystemExit("Belum ada output. Jalankan DAG terlebih dahulu.")

with sqlite3.connect(path) as conn:
    rows = conn.execute(
        """SELECT partition_date, transaction_id, model_version, risk_score, risk_level
           FROM fraud_predictions ORDER BY partition_date DESC, transaction_id LIMIT 50"""
    ).fetchall()
print("date | transaction_id | version | risk_score | risk_level")
for row in rows:
    print(" | ".join(map(str, row)))
print("Total rows in output table:", len(rows), "(display limit 50)")

report_files = sorted((ROOT / "reports").glob("*.json")) if (ROOT / "reports").exists() else []
if report_files:
    print("Latest report:")
    print(json.dumps(json.loads(report_files[-1].read_text()), indent=2))
