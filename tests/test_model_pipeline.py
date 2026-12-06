"""Integration tests for baseline training workflows."""

import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models import experiment_logger
from src.models import pipeline as training
from src.models.dataset import get_predictor_columns
from src.models.decision_tree import build_decision_tree
from src.models.logistic_regression import (
    build_logistic_regression,
)


@pytest.fixture
def model_data() -> pd.DataFrame:
    """Create reproducible synthetic customer data."""

    rng = np.random.default_rng(42)
    size = 200

    frame = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(
                size,
                len(get_predictor_columns()),
            ),
        ),
        columns=get_predictor_columns(),
    )

    frame["customer_id"] = range(1000, 1200)
    frame["prediction_date"] = pd.Timestamp(
        "2011-09-01"
    )

    frame["country"] = rng.choice(
        ["United Kingdom", "France", "Germany"],
        size=size,
    )

    frame["engagement_score"] = 0.0

    frame["churn_label"] = (
        frame["recency_days"] > 50
    ).astype(int)

    return frame


@pytest.fixture
def isolated_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Path:
    """Prevent tests from modifying real model artifacts."""

    monkeypatch.setattr(
        training,
        "get_project_path",
        lambda _: tmp_path,
    )

    monkeypatch.setattr(
        experiment_logger,
        "get_project_path",
        lambda _: tmp_path,
    )

    return tmp_path


@pytest.mark.parametrize(
    "name,builder",
    [
        (
            "logistic_regression",
            build_logistic_regression,
        ),
        (
            "decision_tree",
            build_decision_tree,
        ),
    ],
)
def test_training_and_persistence(
    name: str,
    builder,
    model_data: pd.DataFrame,
    isolated_output: Path,
) -> None:
    """Verify training, metrics, logging and persistence."""

    splits = training.split_dataset(model_data)

    X_train, y_train = training.get_model_inputs(
        splits["train"]
    )

    X_val, y_val = training.get_model_inputs(
        splits["validation"]
    )

    result = training.train_and_evaluate(
        name,
        builder(),
        X_train,
        y_train,
        X_val,
        y_val,
    )

    assert result["model_name"] == name
    assert result["cv_folds"] == 5
    assert result["training_customers"] == len(X_train)
    assert result["validation_customers"] == len(X_val)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "cv_roc_auc_mean",
    ]:
        assert 0 <= result[metric] <= 1

    assert result["training_seconds"] >= 0
    assert result["cv_seconds"] >= 0

    versioned_path = (
        isolated_output / result["artifact_path"]
    )

    latest_path = (
        isolated_output / f"{name}.joblib"
    )

    assert versioned_path.is_file()
    assert latest_path.is_file()

    assert versioned_path.stat().st_size > 0
    assert latest_path.stat().st_size > 0

    restored = joblib.load(versioned_path)

    probabilities = restored.predict_proba(X_val)

    assert probabilities.shape == (len(X_val), 2)
    assert np.isfinite(probabilities).all()

    reference = restored.named_steps[
        "preprocessing"
    ].named_steps["engagement"].reference_

    assert len(reference) == len(X_train)

    log_path = (
        isolated_output / "model_experiments.csv"
    )

    with log_path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    assert len(records) == 1
    assert records[0]["model_name"] == name


def test_complete_baseline_workflow(
    model_data: pd.DataFrame,
    isolated_output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify orchestration of both baseline models."""

    monkeypatch.setattr(
        training,
        "load_model_dataset",
        lambda: model_data.copy(),
    )

    monkeypatch.setattr(
        training,
        "load_interim_dataset",
        lambda _: pd.DataFrame(),
    )

    monkeypatch.setattr(
        training,
        "attach_customer_country",
        lambda dataset, _: dataset,
    )

    monkeypatch.setattr(
        training,
        "save_split_manifest",
        lambda _: isolated_output / "customer_splits.csv",
    )

    comparison = training.run_baseline_training()

    assert len(comparison) == 2

    assert set(comparison["model_name"]) == {
        "logistic_regression",
        "decision_tree",
    }

    assert comparison["roc_auc"].is_monotonic_decreasing

    assert (
        isolated_output / "logistic_regression.joblib"
    ).is_file()

    assert (
        isolated_output / "decision_tree.joblib"
    ).is_file()

    log_path = (
        isolated_output / "model_experiments.csv"
    )

    with log_path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    assert len(records) == 2