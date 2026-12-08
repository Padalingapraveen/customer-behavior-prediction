"""Integration tests for CLV regression training."""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models import (
    ensemble_pipeline,
    regression_logger,
    splitter,
)
from src.models import regression_pipeline as training
from src.models.clv_regression import build_clv_regressor
from src.models.dataset import get_predictor_columns
from src.utils.config import load_config
from sklearn.ensemble import ExtraTreesRegressor

@pytest.fixture
def model_data() -> pd.DataFrame:
    """Create synthetic customer features and regression targets."""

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

    frame["future_clv"] = (
        frame["monetary_total"] * 10
        + rng.normal(0, 20, size=size)
    )

    return frame


@pytest.fixture
def isolated_workflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_data: pd.DataFrame,
) -> Path:
    """Isolate regression training and reduce testing cost."""

    for module in [
        training,
        ensemble_pipeline,
        regression_logger,
        splitter,
    ]:
        monkeypatch.setattr(
            module,
            "get_project_path",
            lambda _: tmp_path,
        )

    config = load_config()

    config["modeling"][
        "regression_cross_validation"
    ]["n_splits"] = 3

    monkeypatch.setattr(
        training,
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

    monkeypatch.setattr(
        training,
        "build_clv_regressor",
        lambda: build_clv_regressor().set_params(
            model__n_estimators=20,
        ),
    )

    return tmp_path


def test_regression_cross_validator() -> None:
    """Verify actual regression cross-validation settings."""

    cv = training.build_regression_cross_validator()

    assert cv.n_splits == 5

    assert cv.shuffle is True

    assert cv.random_state == 42


def test_complete_regression_workflow(
    model_data: pd.DataFrame,
    isolated_workflow: Path,
) -> None:
    """Verify complete regression training and persistence."""

    splits = splitter.split_dataset(model_data)

    manifest = splitter.save_split_manifest(splits)

    original_manifest = manifest.read_bytes()

    comparison = training.run_regression_training()

    assert len(comparison) == 1

    result = comparison.iloc[0]

    assert result["model_name"] == "clv_regression"

    assert result["training_customers"] == len(
        splits["train"]
    )

    assert result["validation_customers"] == len(
        splits["validation"]
    )

    assert result["cv_folds"] == 3

    assert result["mae"] >= 0

    assert result["rmse"] >= result["mae"]

    assert np.isfinite(result["r2"])

    assert result["r2"] <= 1

    assert np.isfinite(result["cv_r2_mean"])

    assert result["cv_r2_std"] >= 0

    assert result["cv_seconds"] >= 0

    assert result["training_seconds"] >= 0

    assert manifest.read_bytes() == original_manifest

    versioned_path = (
        isolated_workflow / result["artifact_path"]
    )

    latest_path = (
        isolated_workflow / "clv_regression.joblib"
    )

    assert versioned_path.is_file()

    assert latest_path.is_file()

    restored = joblib.load(versioned_path)

    latest = joblib.load(latest_path)

    assert isinstance(
        restored.named_steps["model"],
        ExtraTreesRegressor,
    )

    assert isinstance(
        latest.named_steps["model"],
        ExtraTreesRegressor,
    )

    X_val, y_val = training.get_regression_inputs(
        splits["validation"]
    )

    predictions = restored.predict(X_val)

    assert predictions.shape == (len(X_val),)

    assert np.isfinite(predictions).all()

    assert np.allclose(
        predictions,
        latest.predict(X_val),
    )

    metrics = training.evaluate_regression(
        y_val.to_numpy(),
        predictions,
    )

    for metric in ["mae", "rmse", "r2"]:
        assert result[metric] == pytest.approx(
            metrics[metric]
        )

    reference = restored.named_steps[
        "preprocessing"
    ].named_steps["engagement"].reference_

    assert len(reference) == len(splits["train"])

    parameters = json.loads(result["parameters"])

    assert parameters["algorithm"] == "ExtraTreesRegressor"

    assert parameters["n_estimators"] == 20

    assert parameters["max_depth"] == 10

    assert parameters["min_samples_leaf"] == 2

    assert parameters["max_features"] == 1.0

    assert parameters["bootstrap"] is False

    log_path = (
        isolated_workflow / "regression_experiments.csv"
    )

    with log_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 1

    assert records[0]["model_name"] == "clv_regression"
    
    logged_parameters = json.loads(
        records[0]["parameters"]
    )

    assert (
        logged_parameters["algorithm"]
        == "ExtraTreesRegressor"
    )

    assert logged_parameters["n_estimators"] == 20
    
    assert float(records[0]["r2"]) == pytest.approx(
        result["r2"]
    )

    assert not (
        isolated_workflow / "model_experiments.csv"
    ).exists()


def test_missing_manifest(
    isolated_workflow: Path,
) -> None:
    """Reject regression training without the saved manifest."""

    with pytest.raises(
        FileNotFoundError,
        match="Original split manifest",
    ):
        training.run_regression_training()

    assert not list(
        isolated_workflow.glob("*.joblib")
    )


def test_changed_manifest(
    model_data: pd.DataFrame,
    isolated_workflow: Path,
) -> None:
    """Reject changed customer partition assignments."""

    splits = splitter.split_dataset(model_data)

    path = splitter.save_split_manifest(splits)

    manifest = pd.read_csv(path)

    manifest.loc[0, "split"] = "invalid_split"

    manifest.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="assignments have changed",
    ):
        training.run_regression_training()

    assert not list(
        isolated_workflow.glob("*.joblib")
    )