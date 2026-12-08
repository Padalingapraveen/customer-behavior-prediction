"""Integration tests for advanced classification training."""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models import advanced_pipeline as training
from src.models import (
    ensemble_pipeline,
    experiment_logger,
    splitter,
    tuning,
)
from src.models.dataset import get_predictor_columns
from src.utils.config import load_config


@pytest.fixture
def model_data() -> pd.DataFrame:
    """Create reproducible synthetic customer records."""

    rng = np.random.default_rng(42)

    size = 200

    columns = get_predictor_columns()

    frame = pd.DataFrame(
        rng.uniform(1, 100, size=(size, len(columns))),
        columns=columns,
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
def isolated_workflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_data: pd.DataFrame,
) -> Path:
    """Isolate training data, artifacts and tuning settings."""

    for module in [
        ensemble_pipeline,
        experiment_logger,
        splitter,
    ]:
        monkeypatch.setattr(
            module,
            "get_project_path",
            lambda _: tmp_path,
        )

    config = load_config()

    config["modeling"]["tuning"]["n_iter"] = 2

    config["modeling"]["cross_validation"]["n_splits"] = 3

    config["modeling"]["tuning"]["lightgbm"] = {
        "n_estimators": [10, 20],
        "num_leaves": [7, 15],
    }

    config["modeling"]["tuning"]["knn"] = {
        "n_neighbors": [3, 5],
        "weights": ["uniform", "distance"],
    }

    monkeypatch.setattr(
        tuning,
        "load_config",
        lambda: config,
    )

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

    return tmp_path


def test_complete_advanced_workflow(
    model_data: pd.DataFrame,
    isolated_workflow: Path,
) -> None:
    """Verify tuning, evaluation, logging and persistence."""

    splits = splitter.split_dataset(model_data)

    manifest = splitter.save_split_manifest(splits)

    original_manifest = manifest.read_bytes()

    comparison = training.run_advanced_training()

    assert len(comparison) == 2

    assert set(comparison["model_name"]) == {
        "lightgbm",
        "knn",
    }

    assert comparison["roc_auc"].is_monotonic_decreasing

    assert manifest.read_bytes() == original_manifest

    X_val, _ = training.get_model_inputs(
        splits["validation"]
    )

    for _, row in comparison.iterrows():

        name = row["model_name"]

        assert row["training_customers"] == len(
            splits["train"]
        )

        assert row["validation_customers"] == len(
            splits["validation"]
        )

        assert row["cv_folds"] == 3

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]:
            assert 0 <= row[metric] <= 1

        versioned_path = (
            isolated_workflow / row["artifact_path"]
        )

        latest_path = (
            isolated_workflow / f"{name}.joblib"
        )

        assert versioned_path.is_file()

        assert latest_path.is_file()

        restored = joblib.load(versioned_path)

        latest = joblib.load(latest_path)

        probabilities = restored.predict_proba(X_val)

        assert probabilities.shape == (len(X_val), 2)

        assert np.isfinite(probabilities).all()

        assert np.allclose(
            probabilities,
            latest.predict_proba(X_val),
        )

        reference = restored.named_steps[
            "preprocessing"
        ].named_steps["engagement"].reference_

        assert len(reference) == len(splits["train"])

        parameters = json.loads(row["parameters"])

        assert parameters["tuning_candidates"] == 2

        assert parameters["tuning_best_params"]

    log_path = (
        isolated_workflow / "model_experiments.csv"
    )

    with log_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 2

    assert {row["model_name"] for row in records} == {
        "lightgbm",
        "knn",
    }


def test_missing_manifest(
    isolated_workflow: Path,
) -> None:
    """Prevent training without original customer assignments."""

    with pytest.raises(
        FileNotFoundError,
        match="Original split manifest",
    ):
        training.run_advanced_training()

    assert not list(
        isolated_workflow.glob("*.joblib")
    )


def test_changed_manifest(
    model_data: pd.DataFrame,
    isolated_workflow: Path,
) -> None:
    """Prevent training when customer assignments change."""

    splits = splitter.split_dataset(model_data)

    path = splitter.save_split_manifest(splits)

    manifest = pd.read_csv(path)

    manifest.loc[0, "split"] = "invalid_split"

    manifest.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="assignments have changed",
    ):
        training.run_advanced_training()

    assert not list(
        isolated_workflow.glob("*.joblib")
    )