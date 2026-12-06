"""Persist structured machine learning experiment results."""

import csv
from pathlib import Path
from typing import Any

from src.utils.config import get_project_path, load_config


EXPERIMENT_COLUMNS = [
    "experiment_id",
    "timestamp",
    "model_name",
    "random_seed",
    "training_customers",
    "validation_customers",
    "cv_folds",
    "cv_roc_auc_mean",
    "cv_roc_auc_std",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
    "threshold",
    "cv_seconds",
    "training_seconds",
    "parameters",
    "artifact_path",
]


def log_experiment(
    result: dict[str, Any],
) -> Path:
    """Append an experiment to the configured CSV log."""

    config = load_config()

    directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    directory.mkdir(parents=True, exist_ok=True)

    path = directory / config["modeling"]["output"][
        "experiment_log"
    ]

    missing = set(EXPERIMENT_COLUMNS) - set(result)

    if missing:
        raise ValueError(
            f"Missing experiment fields: {sorted(missing)}"
        )

    exists = path.is_file() and path.stat().st_size > 0

    if exists:
        with path.open(
            "r", encoding="utf-8", newline=""
        ) as file:
            header = next(csv.reader(file))

        if header != EXPERIMENT_COLUMNS:
            raise ValueError("Experiment log schema mismatch")

    with path.open(
        "a", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=EXPERIMENT_COLUMNS,
        )

        if not exists:
            writer.writeheader()

        writer.writerow(
            {
                column: result[column]
                for column in EXPERIMENT_COLUMNS
            }
        )

    return path