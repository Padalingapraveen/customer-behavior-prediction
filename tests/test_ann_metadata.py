
"""Tests for ANN metadata and experiment record generation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.ann_cross_validation import (
    ANNCrossValidationResult,
)
from src.models.ann_dataset import (
    ANNPartition,
    ANNPreparedData,
)
from src.models.ann_metadata import (
    build_ann_metadata,
    build_ann_experiment_record,
    to_json_compatible,
)
from src.models.ann_model import build_ann
from src.models.ann_persistence import get_ann_paths
from src.models.ann_trainer import ANNTrainingResult
from src.models.ann_training import ValidationResult
from src.models.evaluation_persistence import (
    save_evaluation_json,
)
from src.models.metrics import evaluate_classification


@pytest.fixture
def components(tmp_path) -> tuple:
    """Create synthetic ANN training and CV results."""

    train_labels = torch.tensor(
        [0, 1] * 5,
        dtype=torch.float32,
    )

    validation_labels = torch.tensor(
        [0, 1, 0, 1],
        dtype=torch.float32,
    )

    train = ANNPartition(
        features=torch.ones(10, 5),
        labels=train_labels,
        customer_ids=tuple(range(10)),
    )

    validation = ANNPartition(
        features=torch.ones(4, 5),
        labels=validation_labels,
        customer_ids=tuple(range(10, 14)),
    )

    preprocessor = Pipeline(
        [("scaler", StandardScaler())]
    )

    preprocessor.fit(np.ones((10, 5)))

    data = ANNPreparedData(
        train=train,
        validation=validation,
        preprocessor=preprocessor,
    )

    labels = validation_labels.numpy()

    probabilities = np.array(
        [0.2, 0.8, 0.3, 0.9]
    )

    metrics = evaluate_classification(
        labels,
        probabilities,
        threshold=0.5,
    )

    result = ANNTrainingResult(
        model=build_ann(5),
        history=pd.DataFrame(
            {
                "epoch": [1, 2],
                "training_loss": [0.6, 0.5],
                "validation_loss": [0.4, 0.45],
            }
        ),
        validation=ValidationResult(
            loss=0.4,
            labels=labels,
            probabilities=probabilities,
            metrics=metrics,
        ),
        best_epoch=1,
        best_score=metrics["roc_auc"],
        epochs_completed=2,
        stopped_early=False,
        training_seconds=1.5,
    )

    cv = ANNCrossValidationResult(
        fold_results=pd.DataFrame(
            {
                "fold": [1, 2, 3, 4, 5],
                "roc_auc": [0.79] * 5,
            }
        ),
        oof_predictions=pd.DataFrame(
            {
                "customer_id": list(range(10)),
                "probability": [0.4, 0.6] * 5,
            }
        ),
        roc_auc_mean=0.79,
        roc_auc_std=0.0,
        recall_mean=0.8,
        recall_std=0.0,
        f1_mean=0.8,
        f1_std=0.0,
        oof_metrics=metrics.copy(),
        cv_seconds=5.0,
    )

    paths = get_ann_paths(tmp_path)

    return result, cv, data, paths


def test_json_compatible_values() -> None:

    result = to_json_compatible(
        {
            "integer": np.int64(5),
            "float": np.float64(0.5),
            "boolean": np.bool_(True),
            "path": Path("ann/model.pt"),
            "tuple": (1, 2),
        }
    )

    assert result == {
        "integer": 5,
        "float": 0.5,
        "boolean": True,
        "path": "ann/model.pt",
        "tuple": [1, 2],
    }

    json.dumps(result, allow_nan=False)


def test_build_metadata(components) -> None:

    metadata = build_ann_metadata(
        *components,
        experiment_id="test-ann",
    )

    assert metadata["experiment_id"] == "test-ann"
    assert metadata["model_name"] == "ann"
    assert metadata["dataset"]["input_dim"] == 5
    assert metadata["dataset"]["training_customers"] == 10
    assert metadata["dataset"]["validation_customers"] == 4
    assert metadata["training"]["best_epoch"] == 1
    assert metadata["independent_test_evaluated"] is False


def test_generated_experiment_id(components) -> None:

    metadata = build_ann_metadata(*components)

    assert len(metadata["experiment_id"]) == 32


def test_performance_target_status(components) -> None:

    metadata = build_ann_metadata(*components)

    targets = metadata["performance_targets"]

    assert targets["validation_targets_met"] is True
    assert targets["cv_roc_auc_met"] is False
    assert targets["cv_recall_met"] is True


def test_cv_limitation_documented(components) -> None:

    metadata = build_ann_metadata(*components)

    assert any(
        "cross-validation ROC-AUC" in limitation
        for limitation in metadata["limitations"]
    )


def test_invalid_experiment_id(components) -> None:

    with pytest.raises(ValueError):
        build_ann_metadata(
            *components,
            experiment_id="",
        )


def test_invalid_history_length(components) -> None:

    result, cv, data, paths = components

    result.epochs_completed = 3

    with pytest.raises(ValueError):
        build_ann_metadata(result, cv, data, paths)


def test_invalid_best_epoch(components) -> None:

    result, cv, data, paths = components

    result.best_epoch = 3

    with pytest.raises(ValueError):
        build_ann_metadata(result, cv, data, paths)


def test_invalid_validation_metric(components) -> None:

    result, cv, data, paths = components

    result.validation.metrics["accuracy"] = 0.5

    with pytest.raises(ValueError):
        build_ann_metadata(result, cv, data, paths)


def test_invalid_checkpoint_score(components) -> None:

    result, cv, data, paths = components

    result.best_score = 0.5

    with pytest.raises(ValueError):
        build_ann_metadata(result, cv, data, paths)


def test_invalid_cv_fold_count(components) -> None:

    result, cv, data, paths = components

    cv.fold_results = cv.fold_results.iloc[:3]

    with pytest.raises(ValueError):
        build_ann_metadata(result, cv, data, paths)


def test_invalid_oof_count(components) -> None:

    result, cv, data, paths = components

    cv.oof_predictions = cv.oof_predictions.iloc[:5]

    with pytest.raises(ValueError):
        build_ann_metadata(result, cv, data, paths)


def test_experiment_record(components) -> None:

    metadata = build_ann_metadata(*components)

    record = build_ann_experiment_record(metadata)

    assert record["experiment_id"] == metadata["experiment_id"]
    assert record["input_dim"] == 5
    assert record["cv_folds"] == 5
    assert record["roc_auc"] == 1.0
    assert record["artifact_path"] == "ann_churn.pt"
    assert isinstance(json.loads(record["parameters"]), dict)


def test_metadata_json_persistence(
    components,
    tmp_path,
) -> None:

    metadata = build_ann_metadata(*components)

    path = tmp_path / "ann_metadata.json"

    save_evaluation_json(metadata, path)

    restored = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert restored == metadata
