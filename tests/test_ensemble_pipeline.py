"""Integration tests for ensemble model training."""

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models import ensemble_pipeline as training
from src.models import experiment_logger, splitter, tuning
from src.models.dataset import get_predictor_columns
from src.models.random_forest import build_random_forest
from src.models.xgboost_model import build_xgboost
from src.utils.config import load_config


@pytest.fixture
def model_data() -> pd.DataFrame:
    """Create reproducible synthetic customer records."""

    rng = np.random.default_rng(42)

    size = 200

    frame = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(size, len(get_predictor_columns())),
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
    """Isolate generated test files from actual artifacts."""

    for module in [
        training,
        experiment_logger,
        splitter,
    ]:
        monkeypatch.setattr(
            module,
            "get_project_path",
            lambda _: tmp_path,
        )

    return tmp_path


@pytest.fixture
def small_search(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Reduce optimization cost during integration testing."""

    config = load_config()

    config["modeling"]["tuning"]["n_iter"] = 2

    config["modeling"]["cross_validation"]["n_splits"] = 3

    config["modeling"]["tuning"]["random_forest"] = {
        "n_estimators": [5, 10],
        "max_depth": [3, 5],
    }

    config["modeling"]["tuning"]["xgboost"] = {
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
    }

    monkeypatch.setattr(
        tuning,
        "load_config",
        lambda: config,
    )

    return config


def test_original_manifest(
    model_data: pd.DataFrame,
    isolated_output: Path,
) -> None:
    """Accept unchanged customer split assignments."""

    splits = splitter.split_dataset(model_data)

    path = splitter.save_split_manifest(splits)

    original = path.read_bytes()

    training.verify_split_manifest(splits)

    assert path.read_bytes() == original


def test_missing_manifest(
    model_data: pd.DataFrame,
    isolated_output: Path,
) -> None:
    """Reject training without the original manifest."""

    splits = splitter.split_dataset(model_data)

    with pytest.raises(
        FileNotFoundError,
        match="Original split manifest",
    ):
        training.verify_split_manifest(splits)


def test_changed_manifest(
    model_data: pd.DataFrame,
    isolated_output: Path,
) -> None:
    """Reject changed customer assignments."""

    splits = splitter.split_dataset(model_data)

    path = splitter.save_split_manifest(splits)

    manifest = pd.read_csv(path)

    manifest.loc[0, "split"] = "invalid_split"

    manifest.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="assignments have changed",
    ):
        training.verify_split_manifest(splits)


def test_invalid_manifest_schema(
    model_data: pd.DataFrame,
    isolated_output: Path,
) -> None:
    """Reject malformed split manifests."""

    splits = splitter.split_dataset(model_data)

    path = splitter.save_split_manifest(splits)

    manifest = pd.read_csv(path)

    manifest["unexpected_column"] = 1

    manifest.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="Invalid split manifest schema",
    ):
        training.verify_split_manifest(splits)


@pytest.mark.parametrize(
    "name",
    ["random_forest", "xgboost"],
)
def test_tuning_and_persistence(
    name: str,
    model_data: pd.DataFrame,
    isolated_output: Path,
    small_search: dict[str, Any],
) -> None:
    """Verify optimization, evaluation and model persistence."""

    splits = splitter.split_dataset(model_data)

    X_train, y_train = training.get_model_inputs(
        splits["train"]
    )

    X_val, y_val = training.get_model_inputs(
        splits["validation"]
    )

    if name == "random_forest":
        model = build_random_forest()
    else:
        model = build_xgboost().set_params(
            model__n_estimators=20,
            model__early_stopping_rounds=5,
        )

    result = training.tune_and_evaluate(
        name,
        model,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    assert result["model_name"] == name

    assert result["cv_folds"] == 3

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

    assert result["cv_seconds"] >= 0

    assert result["training_seconds"] >= 0

    versioned_path = (
        isolated_output / result["artifact_path"]
    )

    latest_path = (
        isolated_output / f"{name}.joblib"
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

    parameters = json.loads(result["parameters"])

    assert parameters["tuning_candidates"] == 2

    assert parameters["tuning_best_params"]

    if name == "xgboost":
        assert 1 <= parameters["best_n_estimators"] <= 20

        preprocessor = restored.named_steps[
            "model"
        ].preprocessor_

    else:
        preprocessor = restored.named_steps[
            "preprocessing"
        ]

    reference = preprocessor.named_steps[
        "engagement"
    ].reference_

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


def test_complete_ensemble_workflow(
    model_data: pd.DataFrame,
    isolated_output: Path,
    small_search: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify complete ensemble training orchestration."""

    splits = splitter.split_dataset(model_data)

    manifest_path = splitter.save_split_manifest(splits)

    original_manifest = manifest_path.read_bytes()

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
        "build_xgboost",
        lambda: build_xgboost().set_params(
            model__n_estimators=20,
            model__early_stopping_rounds=5,
        ),
    )

    comparison = training.run_ensemble_training()

    assert len(comparison) == 2

    assert set(comparison["model_name"]) == {
        "random_forest",
        "xgboost",
    }

    assert comparison["roc_auc"].is_monotonic_decreasing

    assert manifest_path.read_bytes() == original_manifest

    assert (
        isolated_output / "random_forest.joblib"
    ).is_file()

    assert (
        isolated_output / "xgboost.joblib"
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