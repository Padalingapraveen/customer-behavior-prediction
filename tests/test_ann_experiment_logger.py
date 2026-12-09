
"""Tests for structured ANN experiment logging."""

import json

import pandas as pd
import pytest

from src.models.ann_experiment_logger import (
    ANN_EXPERIMENT_COLUMNS,
    log_ann_experiment,
    validate_ann_experiment,
)


@pytest.fixture
def record() -> dict:
    """Create a valid synthetic ANN experiment."""

    return {
        "experiment_id": "ann-test-001",
        "timestamp": "2026-12-09T10:00:00+00:00",
        "model_name": "ann",
        "random_seed": 42,
        "training_customers": 100,
        "validation_customers": 20,
        "cv_folds": 5,
        "cv_roc_auc_mean": 0.79,
        "cv_roc_auc_std": 0.02,
        "accuracy": 0.8,
        "precision": 0.8,
        "recall": 0.8,
        "f1_score": 0.8,
        "roc_auc": 0.82,
        "true_negatives": 8,
        "false_positives": 2,
        "false_negatives": 2,
        "true_positives": 8,
        "threshold": 0.5,
        "cv_seconds": 10.0,
        "training_seconds": 2.0,
        "parameters": json.dumps(
            {"hidden_layers": [128, 64, 32]}
        ),
        "artifact_path": "ann_churn.pt",
        "input_dim": 60,
        "best_epoch": 1,
        "epochs_completed": 11,
        "stopped_early": True,
        "cv_recall_mean": 0.78,
        "cv_recall_std": 0.03,
        "cv_f1_mean": 0.76,
        "cv_f1_std": 0.02,
        "validation_loss": 0.54,
        "preprocessor_path": "ann_preprocessor.joblib",
    }


def test_valid_record(record) -> None:
    validate_ann_experiment(record)


def test_missing_field(record) -> None:
    del record["roc_auc"]

    with pytest.raises(ValueError):
        validate_ann_experiment(record)


@pytest.mark.parametrize(
    "field,value",
    [
        ("roc_auc", 1.2),
        ("recall", -0.1),
        ("precision", float("nan")),
        ("accuracy", True),
        ("cv_roc_auc_std", float("inf")),
        ("input_dim", 0),
        ("training_customers", -1),
        ("validation_customers", True),
        ("best_epoch", 12),
        ("epochs_completed", 0),
        ("true_negatives", -1),
        ("true_positives", 9),
        ("cv_folds", 1),
        ("training_seconds", -1),
        ("validation_loss", float("nan")),
        ("random_seed", -1),
        ("random_seed", True),
        ("stopped_early", "yes"),
        ("experiment_id", ""),
        ("model_name", "random_forest"),
        ("parameters", "[]"),
        ("parameters", "{}"),
        ("parameters", "invalid"),
        ("artifact_path", "model.pkl"),
        ("preprocessor_path", "preprocessor.txt"),
    ],
)
def test_invalid_records(
    record,
    field,
    value,
) -> None:

    record[field] = value

    with pytest.raises(ValueError):
        validate_ann_experiment(record)


def test_invalid_record_type() -> None:

    with pytest.raises(TypeError):
        validate_ann_experiment([])


def test_create_log(record, tmp_path) -> None:

    path = tmp_path / "ann_experiments.csv"

    result = log_ann_experiment(record, path)

    assert result == path

    saved = pd.read_csv(path)

    assert len(saved) == 1
    assert list(saved.columns) == ANN_EXPERIMENT_COLUMNS
    assert saved.iloc[0]["experiment_id"] == "ann-test-001"


def test_append_experiment(record, tmp_path) -> None:

    path = tmp_path / "ann_experiments.csv"

    log_ann_experiment(record, path)

    record["experiment_id"] = "ann-test-002"

    log_ann_experiment(record, path)

    saved = pd.read_csv(path)

    assert len(saved) == 2

    assert saved["experiment_id"].tolist() == [
        "ann-test-001",
        "ann-test-002",
    ]


def test_duplicate_experiment_rejected(
    record,
    tmp_path,
) -> None:

    path = tmp_path / "ann_experiments.csv"

    log_ann_experiment(record, path)

    original = path.read_bytes()

    with pytest.raises(ValueError):
        log_ann_experiment(record, path)

    assert path.read_bytes() == original


def test_invalid_schema(record, tmp_path) -> None:

    path = tmp_path / "ann_experiments.csv"

    pd.DataFrame(
        {"invalid_column": [1]}
    ).to_csv(path, index=False)

    original = path.read_bytes()

    with pytest.raises(ValueError):
        log_ann_experiment(record, path)

    assert path.read_bytes() == original


def test_existing_duplicate_records(
    record,
    tmp_path,
) -> None:

    path = tmp_path / "ann_experiments.csv"

    pd.DataFrame(
        [record, record],
        columns=ANN_EXPERIMENT_COLUMNS,
    ).to_csv(path, index=False)

    record["experiment_id"] = "ann-test-002"

    with pytest.raises(ValueError):
        log_ann_experiment(record, path)
