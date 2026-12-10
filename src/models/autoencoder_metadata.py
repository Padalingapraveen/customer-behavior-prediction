"""Build reproducible validation-only autoencoder experiment metadata."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.models.autoencoder_model import count_trainable_parameters
from src.models.autoencoder_persistence import SUFFIXES, validate_autoencoder_preprocessor
from src.models.autoencoder_plots import validate_training_history
from src.models.autoencoder_preprocessing import AutoencoderPreparedData
from src.models.autoencoder_scoring import AutoencoderScoringResult, calibrate_and_score_validation
from src.models.autoencoder_trainer import AutoencoderTrainingResult
from src.utils.config import load_config


def build_autoencoder_metadata(result: AutoencoderTrainingResult, scoring: AutoencoderScoringResult, data: AutoencoderPreparedData, paths: dict[str, Path], experiment_id: str | None = None) -> dict[str, Any]:
    """Validate aligned results and describe the restored checkpoint."""
    config = load_config()
    settings = config["modeling"]["autoencoder"]
    validate_autoencoder_preprocessor(data.preprocessor)
    validate_training_history(result.history, result.best_epoch)
    if set(paths) != set(SUFFIXES):
        raise ValueError("Invalid artifact schema.")
    if result.model.training or result.epochs_completed != len(result.history) or not np.isfinite(result.training_seconds) or result.training_seconds < 0:
        raise ValueError("Invalid restored training result.")
    if not np.isclose(result.best_score, result.validation.loss, rtol=1e-7, atol=1e-8) or not np.isclose(result.best_score, result.history.validation_loss.min(), rtol=1e-7, atol=1e-8):
        raise ValueError("Restored loss mismatch.")
    if set(result.validation.customer_ids) != set(data.validation.customer_ids) or not set(data.train.customer_ids).isdisjoint(data.validation.customer_ids) or data.preprocessor.training_customers_ != len(data.train) or data.test_customer_count <= 0:
        raise ValueError("Partition alignment mismatch.")
    expected = calibrate_and_score_validation(result.validation)
    if scoring.threshold != expected.threshold or scoring.summary != expected.summary:
        raise ValueError("Scoring metadata mismatch.")
    pd.testing.assert_frame_equal(scoring.scores, expected.scores)
    if experiment_id is None:
        experiment_id = uuid4().hex
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("Invalid experiment identifier.")
    return {
        "schema_version": "1.0", "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": "autoencoder", "framework": "pytorch",
        "task": "customer_behavior_anomaly_detection",
        "evaluation_partition": "validation", "independent_test_evaluated": False,
        "random_seed": config["project"]["random_seed"],
        "prediction_date": config["features"]["prediction_date"],
        "dataset": {"train_customers": len(data.train), "validation_customers": len(data.validation), "reserved_test_customers": data.test_customer_count},
        "architecture": {"input_dim": data.preprocessor.input_dim, "hidden_dim": settings["hidden_dim"], "latent_dim": settings["latent_dim"], "trainable_parameters": count_trainable_parameters(result.model)},
        "parameters": {k: v for k, v in settings.items() if k != "output"},
        "preprocessing": {"features": list(data.preprocessor.feature_names), "log_features": list(data.preprocessor.log_features), "scaling": "standard", "fit_partition": "train"},
        "training": {"best_epoch": result.best_epoch, "epochs_completed": result.epochs_completed, "best_validation_loss": result.best_score, "stopped_early": result.stopped_early, "training_seconds": result.training_seconds},
        "threshold": asdict(scoring.threshold), "validation_metrics": scoring.summary.copy(),
        "environment": {"torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__},
        "artifacts": {k: v.name for k, v in paths.items()},
        "limitations": ["Validation is used for checkpoint selection and threshold calibration.", "No anomaly ground-truth labels or independent test evaluation.", "Flagged customers require manual review; scores are not fraud probabilities.", "Single historical cutoff does not establish future temporal generalization."],
    }


def build_autoencoder_experiment_record(metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten metadata into a structured experiment record."""
    return {**{k: metadata[k] for k in ("experiment_id", "timestamp_utc", "model_name", "random_seed", "evaluation_partition", "independent_test_evaluated")}, **metadata["dataset"], **metadata["architecture"], **metadata["training"], "threshold_percentile": metadata["threshold"]["percentile"], **metadata["validation_metrics"]}
