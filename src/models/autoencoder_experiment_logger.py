"""Maintain structured autoencoder experiment records."""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.autoencoder_persistence import get_autoencoder_paths
from src.models.evaluation_persistence import save_evaluation_csv, validate_destination


EXPERIMENT_COLUMNS = (
    "experiment_id", "timestamp_utc", "model_name", "random_seed",
    "evaluation_partition", "independent_test_evaluated", "train_customers",
    "validation_customers", "reserved_test_customers", "input_dim", "hidden_dim",
    "latent_dim", "trainable_parameters", "best_epoch", "epochs_completed",
    "best_validation_loss", "stopped_early", "training_seconds", "threshold_percentile",
    "customer_count", "anomaly_count", "non_anomaly_count", "anomaly_rate",
    "threshold", "mean_error", "median_error", "std_error", "min_error", "max_error",
)


def validate_autoencoder_experiment(record: dict[str, Any]) -> None:
    """Reject malformed validation experiment records."""
    if set(record) != set(EXPERIMENT_COLUMNS):
        raise ValueError("Invalid experiment schema.")
    for key in ("experiment_id", "timestamp_utc"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"Invalid {key}.")
    if record["model_name"] != "autoencoder" or record["evaluation_partition"] != "validation" or record["independent_test_evaluated"] is not False or not isinstance(record["stopped_early"], bool):
        raise ValueError("Invalid experiment provenance.")
    numeric = set(EXPERIMENT_COLUMNS) - {"experiment_id", "timestamp_utc", "model_name", "evaluation_partition", "independent_test_evaluated", "stopped_early"}
    for key in numeric:
        value = record[key]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid numeric field: {key}")
    count = record["customer_count"]
    if count <= 0 or count != record["validation_customers"] or record["anomaly_count"] + record["non_anomaly_count"] != count or not np.isclose(record["anomaly_rate"], record["anomaly_count"] / count) or not 0 < record["threshold_percentile"] < 100 or not 1 <= record["best_epoch"] <= record["epochs_completed"]:
        raise ValueError("Inconsistent experiment metrics.")


def log_autoencoder_experiment(record: dict[str, Any], path: Path | None = None) -> Path:
    """Append a unique experiment with atomic CSV replacement."""
    validate_autoencoder_experiment(record)
    path = Path(path) if path is not None else get_autoencoder_paths()["experiment_log"]
    validate_destination(path, ".csv")
    frame = pd.DataFrame([record], columns=EXPERIMENT_COLUMNS)
    if path.exists():
        previous = pd.read_csv(path, dtype={"experiment_id": str})
        if tuple(previous.columns) != EXPERIMENT_COLUMNS or previous.experiment_id.duplicated().any() or record["experiment_id"] in set(previous.experiment_id):
            raise ValueError("Invalid or duplicate experiment history.")
        frame = pd.concat([previous, frame], ignore_index=True)
    return save_evaluation_csv(frame, path)
