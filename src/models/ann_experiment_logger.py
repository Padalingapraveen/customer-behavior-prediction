
"""Structured experiment logging for ANN churn models."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.ann_persistence import get_ann_paths
from src.models.evaluation_persistence import (
    save_evaluation_csv,
)
from src.models.experiment_logger import EXPERIMENT_COLUMNS


ANN_EXPERIMENT_COLUMNS = [
    *EXPERIMENT_COLUMNS,
    "input_dim",
    "best_epoch",
    "epochs_completed",
    "stopped_early",
    "cv_recall_mean",
    "cv_recall_std",
    "cv_f1_mean",
    "cv_f1_std",
    "validation_loss",
    "preprocessor_path",
]

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "threshold",
    "cv_roc_auc_mean",
    "cv_roc_auc_std",
    "cv_recall_mean",
    "cv_recall_std",
    "cv_f1_mean",
    "cv_f1_std",
]

COUNT_COLUMNS = [
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
]

POSITIVE_INTEGER_COLUMNS = [
    "training_customers",
    "validation_customers",
    "cv_folds",
    "input_dim",
    "best_epoch",
    "epochs_completed",
]

NON_NEGATIVE_COLUMNS = [
    "cv_seconds",
    "training_seconds",
    "validation_loss",
]

STRING_COLUMNS = [
    "experiment_id",
    "timestamp",
    "model_name",
    "parameters",
    "artifact_path",
    "preprocessor_path",
]


def validate_ann_experiment(
    result: dict[str, Any],
) -> None:
    """Validate an ANN experiment before persistence."""

    if not isinstance(result, dict):
        raise TypeError(
            "Experiment must be a dictionary"
        )

    missing = set(ANN_EXPERIMENT_COLUMNS) - set(result)

    if missing:
        raise ValueError(
            f"Missing ANN experiment fields: {sorted(missing)}"
        )

    for name in STRING_COLUMNS:
        value = result[name]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Invalid experiment field: {name}"
            )

    if result["model_name"] != "ann":
        raise ValueError(
            "Expected ANN model name"
        )

    parameters = json.loads(result["parameters"])

    if not isinstance(parameters, dict) or not parameters:
        raise ValueError(
            "Parameters must be a non-empty JSON object"
        )

    json.dumps(parameters, allow_nan=False)

    for name in METRIC_COLUMNS:
        value = result[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value, (int, float, np.number)
            )
            or not np.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                f"Invalid metric: {name}"
            )

    for name in POSITIVE_INTEGER_COLUMNS:
        value = result[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value <= 0
        ):
            raise ValueError(
                f"Invalid positive integer: {name}"
            )

    for name in COUNT_COLUMNS:
        value = result[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 0
        ):
            raise ValueError(
                f"Invalid confusion matrix count: {name}"
            )

    for name in NON_NEGATIVE_COLUMNS:
        value = result[name]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value, (int, float, np.number)
            )
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"Invalid measurement: {name}"
            )

    seed = result["random_seed"]

    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError("Invalid random seed")

    if not isinstance(
        result["stopped_early"],
        (bool, np.bool_),
    ):
        raise ValueError(
            "Early stopping status must be boolean"
        )

    if result["best_epoch"] > result["epochs_completed"]:
        raise ValueError(
            "Best epoch exceeds completed epochs"
        )

    if sum(
        result[name] for name in COUNT_COLUMNS
    ) != result["validation_customers"]:
        raise ValueError(
            "Confusion matrix customer count mismatch"
        )

    if result["cv_folds"] < 2:
        raise ValueError(
            "At least two CV folds are required"
        )

    if Path(result["artifact_path"]).suffix != ".pt":
        raise ValueError("Invalid model artifact")

    if (
        Path(result["preprocessor_path"]).suffix
        != ".joblib"
    ):
        raise ValueError("Invalid preprocessor artifact")


def log_ann_experiment(
    result: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """Append an ANN experiment using atomic CSV replacement."""

    validate_ann_experiment(result)

    if path is None:
        path = get_ann_paths()["experiment_log"]

    path = Path(path)

    if path.is_symlink():
        raise ValueError(
            "Symbolic-link experiment logs are not supported"
        )

    record = pd.DataFrame(
        [
            {
                name: result[name]
                for name in ANN_EXPERIMENT_COLUMNS
            }
        ],
        columns=ANN_EXPERIMENT_COLUMNS,
    )

    if path.exists():

        existing = pd.read_csv(
            path,
            dtype={
                name: str for name in STRING_COLUMNS
            },
            keep_default_na=False,
            float_precision="round_trip",
        )

        if list(existing.columns) != ANN_EXPERIMENT_COLUMNS:
            raise ValueError(
                "ANN experiment log schema mismatch"
            )

        if existing["experiment_id"].duplicated().any():
            raise ValueError(
                "Existing log contains duplicate experiments"
            )

        for previous in existing.to_dict("records"):
            validate_ann_experiment(previous)

        if result["experiment_id"] in set(
            existing["experiment_id"]
        ):
            raise ValueError(
                "Duplicate ANN experiment ID"
            )

        record = pd.concat(
            [existing, record],
            ignore_index=True,
        )

    return save_evaluation_csv(record, path)
