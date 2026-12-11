
"""Run model training directly from Codespaces terminal."""

import json
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "dags"))

from ml_pipeline_logic import (
    prepare_training_dataset,
    train_and_save_model,
)


if __name__ == "__main__":

    dataset = prepare_training_dataset()

    print("Dataset created:", dataset)

    metrics = train_and_save_model(dataset)

    print(json.dumps(metrics, indent=2))
