
"""Structured experiment logging for LSTM purchase timing."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.ann_persistence import validate_artifact_path
from src.models.evaluation_persistence import save_evaluation_csv
from src.models.lstm_persistence import get_lstm_paths


STRING_COLUMNS = [
    "experiment_id",
    "timestamp",
    "model_name",
    "parameters",
    "artifact_path",
    "preprocessor_path",
]

INTEGER_COLUMNS = [
    "training_customers",
    "validation_customers",
    "input_dim",
    "cv_folds",
    "best_epoch",
    "epochs_completed",
]

NON_NEGATIVE_COLUMNS = [
    "mae",
    "rmse",
    "cv_mae_mean",
    "cv_mae_std",
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_r2_std",
    "oof_mae",
    "oof_rmse",
    "mean_baseline_mae",
    "median_baseline_mae",
    "validation_loss",
    "training_seconds",
    "cv_seconds",
]

SIGNED_COLUMNS = [
    "r2",
    "cv_r2_mean",
    "oof_r2",
    "mean_baseline_improvement_pct",
    "median_baseline_improvement_pct",
]

LSTM_EXPERIMENT_COLUMNS = [
    *STRING_COLUMNS,
    "random_seed",
    *INTEGER_COLUMNS,
    *NON_NEGATIVE_COLUMNS,
    *SIGNED_COLUMNS,
    "stopped_early",
]


def validate_lstm_experiment(
    record: dict[str, Any],
) -> None:
    """Validate regression experiment measurements and metadata."""

    if not isinstance(record, dict):
        raise TypeError("Experiment must be a dictionary.")

    missing = set(LSTM_EXPERIMENT_COLUMNS) - set(record)

    if missing:
        raise ValueError(
            f"Missing LSTM experiment fields: {sorted(missing)}"
        )

    for name in STRING_COLUMNS:
        value = record[name]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid experiment field: {name}")

    if record["model_name"] != "lstm":
        raise ValueError("Expected LSTM model name.")

    timestamp = datetime.fromisoformat(record["timestamp"])

    if timestamp.tzinfo is None:
        raise ValueError("Timestamp must include a timezone.")

    parameters = json.loads(record["parameters"])

    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Invalid experiment parameters.")

    json.dumps(parameters, allow_nan=False)

    for name in INTEGER_COLUMNS:
        value = record[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value <= 0
        ):
            raise ValueError(f"Invalid positive integer: {name}")

    seed = record["random_seed"]

    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError("Invalid random seed.")

    for name in NON_NEGATIVE_COLUMNS + SIGNED_COLUMNS:
        value = record[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.number))
            or not np.isfinite(value)
        ):
            raise ValueError(f"Invalid measurement: {name}")

        if name in NON_NEGATIVE_COLUMNS and value < 0:
            raise ValueError(f"Negative measurement: {name}")

    for name in ("r2", "cv_r2_mean", "oof_r2"):
        if record[name] > 1:
            raise ValueError(f"Invalid R2 measurement: {name}")

    if record["cv_folds"] < 2:
        raise ValueError("At least two CV folds are required.")

    if record["best_epoch"] > record["epochs_completed"]:
        raise ValueError("Invalid best epoch.")

    if not isinstance(
        record["stopped_early"],
        (bool, np.bool_),
    ):
        raise ValueError("Invalid early stopping status.")

    if Path(record["artifact_path"]).suffix != ".pt":
        raise ValueError("Invalid model artifact.")

    if Path(record["preprocessor_path"]).suffix != ".joblib":
        raise ValueError("Invalid preprocessor artifact.")


def log_lstm_experiment(
    record: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """Append a verified LSTM experiment to the CSV log."""

    validate_lstm_experiment(record)

    if path is None:
        path = get_lstm_paths()["experiment_log"]

    path = validate_artifact_path(path, ".csv")

    dataframe = pd.DataFrame(
        [
            {
                name: record[name]
                for name in LSTM_EXPERIMENT_COLUMNS
            }
        ],
        columns=LSTM_EXPERIMENT_COLUMNS,
    )

    if path.exists():
        existing = pd.read_csv(
            path,
            dtype={name: str for name in STRING_COLUMNS},
            keep_default_na=False,
            float_precision="round_trip",
        )

        if list(existing.columns) != LSTM_EXPERIMENT_COLUMNS:
            raise ValueError("LSTM experiment log schema mismatch.")

        if existing["experiment_id"].duplicated().any():
            raise ValueError("Existing duplicate experiment IDs.")

        for previous in existing.to_dict("records"):
            validate_lstm_experiment(previous)

        if record["experiment_id"] in set(
            existing["experiment_id"]
        ):
            raise ValueError("Duplicate LSTM experiment ID.")

        dataframe = pd.concat(
            [existing, dataframe],
            ignore_index=True,
        )

    return save_evaluation_csv(dataframe, path)
