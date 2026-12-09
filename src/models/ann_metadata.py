
"""Build reproducible metadata for trained ANN models."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import sklearn
import torch

from src.models.ann_cross_validation import (
    ANNCrossValidationResult,
)
from src.models.ann_dataset import ANNPreparedData
from src.models.ann_experiment_logger import (
    validate_ann_experiment,
)
from src.models.ann_trainer import ANNTrainingResult
from src.models.metrics import evaluate_classification

from src.utils.config import load_config


def to_json_compatible(value: Any) -> Any:
    """Convert numerical values into JSON-compatible objects."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return value.as_posix()

    if isinstance(value, dict):
        return {
            str(key): to_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_json_compatible(item)
            for item in value
        ]

    return value


def build_ann_metadata(
    result: ANNTrainingResult,
    cv_result: ANNCrossValidationResult,
    data: ANNPreparedData,
    paths: dict[str, Path],
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Create metadata for an official ANN experiment."""

    config = load_config()

    modeling = config["modeling"]
    settings = modeling["ann"]
    targets = modeling["performance_targets"]

    threshold = modeling["classification"][
        "probability_threshold"
    ]

    if experiment_id is None:
        experiment_id = uuid4().hex

    if (
        not isinstance(experiment_id, str)
        or not experiment_id.strip()
    ):
        raise ValueError("Invalid experiment ID")

    if data.train.input_dim != data.validation.input_dim:
        raise ValueError(
            "Training and validation dimensions differ"
        )

    if len(result.history) != result.epochs_completed:
        raise ValueError(
            "Training history length mismatch"
        )

    if not 1 <= result.best_epoch <= result.epochs_completed:
        raise ValueError("Invalid best epoch")

    if result.epochs_completed > settings["max_epochs"]:
        raise ValueError("Invalid completed epoch count")

    if len(result.validation.labels) != len(data.validation):
        raise ValueError(
            "Validation customer count mismatch"
        )

    np.testing.assert_array_equal(
        result.validation.labels,
        data.validation.labels.numpy(),
    )

    metrics = evaluate_classification(
        result.validation.labels,
        result.validation.probabilities,
        threshold=threshold,
    )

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
        metrics["roc_auc"],
        rtol=1e-7,
        atol=1e-8,
    ):
        raise ValueError(
            "Restored checkpoint score mismatch"
        )

    folds = len(cv_result.fold_results)

    if folds != settings["cross_validation"]["n_splits"]:
        raise ValueError(
            "Cross-validation fold count mismatch"
        )

    if len(cv_result.oof_predictions) != len(data.train):
        raise ValueError(
            "Out-of-fold customer count mismatch"
        )

    parameters = {
        key: value
        for key, value in settings.items()
        if key != "output"
    }

    auc_met = (
        metrics["roc_auc"] >= targets["churn_roc_auc"]
    )

    recall_met = (
        metrics["recall"] >= targets["churn_recall"]
    )

    metadata = {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": "ann",
        "framework": "pytorch",
        "task": "binary_churn_classification",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "independent_test_evaluated": False,
        "random_seed": config["project"]["random_seed"],

        "dataset": {
            "training_customers": len(data.train),
            "validation_customers": len(data.validation),
            "input_dim": data.train.input_dim,
        },

        "architecture": {
            "input_dim": data.train.input_dim,
            "hidden_layers": settings["hidden_layers"],
            "activation": settings["activation"],
            "batch_normalization": settings[
                "batch_normalization"
            ],
            "dropout": settings["dropout"],
            "output_dim": 1,
            "output_type": "logit",
            "probability_transform": "sigmoid",
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in result.model.parameters()
                if parameter.requires_grad
            ),
        },

        "parameters": parameters,

        "training": {
            "best_epoch": result.best_epoch,
            "best_score": result.best_score,
            "epochs_completed": result.epochs_completed,
            "stopped_early": result.stopped_early,
            "training_seconds": result.training_seconds,
            "validation_loss": result.validation.loss,
        },

        "cross_validation": {
            "folds": folds,
            "roc_auc_mean": cv_result.roc_auc_mean,
            "roc_auc_std": cv_result.roc_auc_std,
            "recall_mean": cv_result.recall_mean,
            "recall_std": cv_result.recall_std,
            "f1_mean": cv_result.f1_mean,
            "f1_std": cv_result.f1_std,
            "oof_metrics": cv_result.oof_metrics,
            "cv_seconds": cv_result.cv_seconds,
            "fold_results": cv_result.fold_results.to_dict(
                "records"
            ),
        },

        "validation_metrics": metrics,

        "performance_targets": {
            "roc_auc_target": targets["churn_roc_auc"],
            "recall_target": targets["churn_recall"],
            "validation_roc_auc_met": auc_met,
            "validation_recall_met": recall_met,
            "validation_targets_met": auc_met and recall_met,
            "cv_roc_auc_met": (
                cv_result.roc_auc_mean
                >= targets["churn_roc_auc"]
            ),
            "cv_recall_met": (
                cv_result.recall_mean
                >= targets["churn_recall"]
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
            for name in [
                "model",
                "preprocessor",
                "metadata",
                "experiment_log",
                "training_history",
                "learning_curves",
            ]
        },

        "limitations": [
            "Independent test evaluation has not been performed.",
            "Validation data was used for checkpoint selection.",
            "Random customer splits do not establish temporal generalization.",
            "Historical customer behavior may change over time.",
        ],
    }

    if not metadata["performance_targets"]["cv_roc_auc_met"]:
        metadata["limitations"].append(
            "Mean cross-validation ROC-AUC is below the configured target."
        )

    metadata = to_json_compatible(metadata)

    json.dumps(
        metadata,
        allow_nan=False,
    )

    return metadata


def build_ann_experiment_record(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Convert ANN metadata into a structured CSV record."""

    dataset = metadata["dataset"]
    training = metadata["training"]
    cv = metadata["cross_validation"]
    metrics = metadata["validation_metrics"]
    artifacts = metadata["artifacts"]

    record = {
        "experiment_id": metadata["experiment_id"],
        "timestamp": metadata["timestamp"],
        "model_name": metadata["model_name"],
        "random_seed": metadata["random_seed"],

        "training_customers": dataset["training_customers"],
        "validation_customers": dataset["validation_customers"],
        "input_dim": dataset["input_dim"],

        "cv_folds": cv["folds"],
        "cv_roc_auc_mean": cv["roc_auc_mean"],
        "cv_roc_auc_std": cv["roc_auc_std"],
        "cv_recall_mean": cv["recall_mean"],
        "cv_recall_std": cv["recall_std"],
        "cv_f1_mean": cv["f1_mean"],
        "cv_f1_std": cv["f1_std"],

        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],

        "true_negatives": metrics["true_negatives"],
        "false_positives": metrics["false_positives"],
        "false_negatives": metrics["false_negatives"],
        "true_positives": metrics["true_positives"],

        "threshold": metrics["threshold"],

        "cv_seconds": cv["cv_seconds"],
        "training_seconds": training["training_seconds"],
        "validation_loss": training["validation_loss"],

        "best_epoch": training["best_epoch"],
        "epochs_completed": training["epochs_completed"],
        "stopped_early": training["stopped_early"],

        "parameters": json.dumps(
            metadata["parameters"],
            sort_keys=True,
            allow_nan=False,
        ),

        "artifact_path": artifacts["model"],
        "preprocessor_path": artifacts["preprocessor"],
    }

    validate_ann_experiment(record)

    return record
