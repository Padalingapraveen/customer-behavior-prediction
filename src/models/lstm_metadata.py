
"""Build reproducible metadata for trained LSTM models."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import sklearn
import torch

from src.models.ann_metadata import to_json_compatible
from src.models.lstm_baselines import (
    compare_timing_models,
    fit_timing_baselines,
)
from src.models.lstm_cross_validation import LSTMCrossValidationResult
from src.models.lstm_dataset import LSTMPreparedData
from src.models.lstm_experiment_logger import validate_lstm_experiment
from src.models.lstm_persistence import validate_lstm_preprocessor
from src.models.lstm_plots import validate_training_history
from src.models.lstm_trainer import LSTMTrainingResult
from src.models.regression_metrics import evaluate_regression
from src.utils.config import load_config


def calculate_mae_improvement(
    baseline_mae: float,
    model_mae: float,
) -> float:
    """Calculate percentage MAE improvement over a baseline."""

    if (
        not np.isfinite([baseline_mae, model_mae]).all()
        or baseline_mae <= 0
        or model_mae < 0
    ):
        raise ValueError("Invalid baseline improvement inputs.")

    return float(
        (baseline_mae - model_mae)
        / baseline_mae
        * 100
    )


def build_lstm_metadata(
    result: LSTMTrainingResult,
    cv_result: LSTMCrossValidationResult,
    data: LSTMPreparedData,
    paths: dict[str, Path],
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Create validated metadata for an official LSTM experiment."""

    config = load_config()
    settings = config["modeling"]["lstm"]
    horizon = config["features"]["churn_window_days"]

    if experiment_id is None:
        experiment_id = uuid4().hex

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("Invalid experiment ID.")

    validate_lstm_preprocessor(data.preprocessor)

    if data.preprocessor.training_customers_ != len(data.train):
        raise ValueError("Preprocessor training count mismatch.")

    if not (
        data.train.input_dim
        == data.validation.input_dim
        == data.preprocessor.input_dim
        == result.model.input_dim
    ):
        raise ValueError("LSTM input dimension mismatch.")

    if not set(data.train.customer_ids).isdisjoint(
        data.validation.customer_ids
    ):
        raise ValueError("Training and validation overlap.")

    validate_training_history(
        result.history,
        result.best_epoch,
    )

    if len(result.history) != result.epochs_completed:
        raise ValueError("Training history length mismatch.")

    if result.epochs_completed > settings["max_epochs"]:
        raise ValueError("Invalid completed epoch count.")

    if result.model.training:
        raise ValueError("Expected restored evaluation model.")

    if tuple(result.validation.customer_ids) != tuple(
        data.validation.customer_ids
    ):
        raise ValueError("Validation customer alignment mismatch.")

    np.testing.assert_array_equal(
        result.validation.targets,
        data.validation.targets.numpy(),
    )

    baselines = fit_timing_baselines(
        data.train.targets.numpy()
    )

    comparison = compare_timing_models(
        baselines,
        result.validation.targets,
        result.validation.predictions,
    )

    metrics = comparison["lstm"]

    for name, value in metrics.items():
        if not np.isclose(
            value,
            result.validation.metrics[name],
            rtol=1e-7,
            atol=1e-8,
        ):
            raise ValueError(
                f"Validation metric mismatch: {name}"
            )

    if not np.isclose(
        result.best_score,
        metrics["mae"],
        rtol=1e-7,
        atol=1e-8,
    ):
        raise ValueError("Best checkpoint score mismatch.")

    folds = len(cv_result.fold_results)

    if folds != settings["cross_validation"]["n_splits"]:
        raise ValueError("Cross-validation fold count mismatch.")

    oof = cv_result.oof_predictions

    if (
        len(oof) != len(data.train)
        or not oof["customer_id"].is_unique
        or set(oof["customer_id"]) != set(data.train.customer_ids)
    ):
        raise ValueError("Invalid OOF customer coverage.")

    ordered_oof = oof.set_index("customer_id").loc[
        list(data.train.customer_ids)
    ]

    np.testing.assert_allclose(
        ordered_oof["actual"].to_numpy(),
        data.train.targets.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    for metric in ("mae", "rmse", "r2"):
        values = cv_result.fold_results[metric].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid CV metric: {metric}")

        if not np.isclose(
            values.mean(),
            getattr(cv_result, f"{metric}_mean"),
        ):
            raise ValueError(f"CV mean mismatch: {metric}")

        if not np.isclose(
            values.std(ddof=0),
            getattr(cv_result, f"{metric}_std"),
        ):
            raise ValueError(f"CV standard deviation mismatch: {metric}")

    oof_metrics = evaluate_regression(
        oof["actual"].to_numpy(),
        oof["predicted"].to_numpy(),
    )

    for name, value in oof_metrics.items():
        if not np.isclose(
            value,
            cv_result.oof_metrics[name],
            rtol=1e-7,
            atol=1e-8,
        ):
            raise ValueError(f"OOF metric mismatch: {name}")

    baseline_improvements = {
        name: calculate_mae_improvement(
            comparison[name]["mae"],
            metrics["mae"],
        )
        for name in ("mean", "median")
    }

    oof_improvements = {
        name: calculate_mae_improvement(
            cv_result.baseline_oof_metrics[name]["mae"],
            oof_metrics["mae"],
        )
        for name in ("mean", "median")
    }

    metadata = {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": "lstm",
        "framework": "pytorch",
        "task": "purchase_timing_regression",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "independent_test_evaluated": False,
        "random_seed": config["project"]["random_seed"],
        "target": {
            "column": config["modeling"]["targets"]["purchase_timing"],
            "unit": "days",
            "prediction_date": config["features"]["prediction_date"],
            "horizon_days": horizon,
            "conditional_on_purchase": True,
        },
        "dataset": {
            "training_customers": len(data.train),
            "validation_customers": len(data.validation),
            "input_dim": data.train.input_dim,
            "training_events": data.preprocessor.training_events_,
        },
        "architecture": {
            "input_dim": result.model.input_dim,
            "hidden_size": result.model.hidden_size,
            "num_layers": result.model.num_layers,
            "dropout": result.model.dropout.p,
            "bidirectional": False,
            "max_sequence_length": result.model.max_sequence_length,
            "output_dim": 1,
            "output_transform": "sigmoid_times_horizon",
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in result.model.parameters()
                if parameter.requires_grad
            ),
        },
        "preprocessing": {
            "numeric_features": data.preprocessor.numeric_features,
            "categories": data.preprocessor.categories,
            "feature_names": data.preprocessor.feature_names,
            "numeric_transform": settings["numeric_transform"],
            "fit_partition": "training",
        },
        "parameters": {
            key: value
            for key, value in settings.items()
            if key != "output"
        },
        "training": {
            "best_epoch": result.best_epoch,
            "best_score": result.best_score,
            "monitor": "mae",
            "epochs_completed": result.epochs_completed,
            "stopped_early": result.stopped_early,
            "training_seconds": result.training_seconds,
            "validation_loss": result.validation.loss,
        },
        "cross_validation": {
            "folds": folds,
            "mae_mean": cv_result.mae_mean,
            "mae_std": cv_result.mae_std,
            "rmse_mean": cv_result.rmse_mean,
            "rmse_std": cv_result.rmse_std,
            "r2_mean": cv_result.r2_mean,
            "r2_std": cv_result.r2_std,
            "oof_metrics": oof_metrics,
            "baseline_oof_metrics": cv_result.baseline_oof_metrics,
            "baseline_improvement_pct": oof_improvements,
            "cv_seconds": cv_result.cv_seconds,
            "fold_results": cv_result.fold_results.to_dict("records"),
        },
        "validation_metrics": metrics,
        "baseline_comparison": comparison,
        "baseline_improvement_pct": baseline_improvements,
        "performance_targets": {
            "prd_numeric_target_specified": False,
            "validation_mae_beats_mean": (
                baseline_improvements["mean"] > 0
            ),
            "validation_mae_beats_median": (
                baseline_improvements["median"] > 0
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "device": settings["device"],
        },
        "artifacts": {
            name: Path(paths[name]).name
            for name in (
                "model",
                "preprocessor",
                "metadata",
                "experiment_log",
                "training_history",
                "learning_curves",
            )
        },
        "limitations": [
            "Independent test evaluation has not been performed.",
            "Validation data was used for checkpoint selection.",
            "Timing is conditional on purchasing within the horizon.",
            "Customers without observed purchases are excluded.",
            "Random customer splits do not establish temporal generalization.",
            "Predictions should not be treated as exact purchase dates.",
            "Older events beyond the sequence limit are excluded.",
        ],
    }

    metadata = to_json_compatible(metadata)

    json.dumps(metadata, allow_nan=False)

    return metadata


def build_lstm_experiment_record(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Convert LSTM metadata into a structured CSV record."""

    dataset = metadata["dataset"]
    training = metadata["training"]
    cv = metadata["cross_validation"]
    metrics = metadata["validation_metrics"]
    comparison = metadata["baseline_comparison"]
    improvements = metadata["baseline_improvement_pct"]

    record = {
        "experiment_id": metadata["experiment_id"],
        "timestamp": metadata["timestamp"],
        "model_name": metadata["model_name"],
        "random_seed": metadata["random_seed"],
        "training_customers": dataset["training_customers"],
        "validation_customers": dataset["validation_customers"],
        "input_dim": dataset["input_dim"],
        "cv_folds": cv["folds"],
        "best_epoch": training["best_epoch"],
        "epochs_completed": training["epochs_completed"],
        "stopped_early": training["stopped_early"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "cv_mae_mean": cv["mae_mean"],
        "cv_mae_std": cv["mae_std"],
        "cv_rmse_mean": cv["rmse_mean"],
        "cv_rmse_std": cv["rmse_std"],
        "cv_r2_mean": cv["r2_mean"],
        "cv_r2_std": cv["r2_std"],
        "oof_mae": cv["oof_metrics"]["mae"],
        "oof_rmse": cv["oof_metrics"]["rmse"],
        "oof_r2": cv["oof_metrics"]["r2"],
        "mean_baseline_mae": comparison["mean"]["mae"],
        "median_baseline_mae": comparison["median"]["mae"],
        "mean_baseline_improvement_pct": improvements["mean"],
        "median_baseline_improvement_pct": improvements["median"],
        "validation_loss": training["validation_loss"],
        "training_seconds": training["training_seconds"],
        "cv_seconds": cv["cv_seconds"],
        "parameters": json.dumps(
            metadata["parameters"],
            sort_keys=True,
            allow_nan=False,
        ),
        "artifact_path": metadata["artifacts"]["model"],
        "preprocessor_path": metadata["artifacts"]["preprocessor"],
    }

    validate_lstm_experiment(record)

    return record
