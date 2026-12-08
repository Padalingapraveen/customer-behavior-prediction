"""Unit tests for customer lifetime value regression."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_regressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.model_selection import KFold, cross_val_score

from src.models import clv_regression
from src.models.clv_regression import build_clv_regressor
from src.models.dataset import get_predictor_columns
from src.utils.config import load_config


@pytest.fixture
def model_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create reproducible synthetic regression data."""

    rng = np.random.default_rng(42)

    columns = get_predictor_columns()

    X = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(150, len(columns)),
        ),
        columns=columns,
    )

    X["country"] = rng.choice(
        ["United Kingdom", "France", "Germany"],
        size=len(X),
    )

    X["engagement_score"] = 0.0

    y = (
        X["monetary_total"] * 10
        + rng.normal(0, 20, size=len(X))
    )

    return X, y


def test_configuration() -> None:
    """Verify selected Extra Trees regression parameters."""

    model = build_clv_regressor()

    estimator = model.named_steps["model"]

    assert isinstance(
        estimator,
        ExtraTreesRegressor,
    )

    assert estimator.n_estimators == 200
    assert estimator.max_depth == 10
    assert estimator.min_samples_split == 2
    assert estimator.min_samples_leaf == 2
    assert estimator.max_features == 1.0
    assert estimator.bootstrap is False
    assert estimator.n_jobs == 1
    assert estimator.random_state == 42


def test_random_forest_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify original Random Forest remains reproducible."""

    config = load_config()

    config["modeling"]["clv_regression"] = {
        "algorithm": "random_forest",
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "bootstrap": True,
        "n_jobs": 1,
    }

    monkeypatch.setattr(
        clv_regression,
        "load_config",
        lambda: config,
    )

    model = build_clv_regressor()

    estimator = model.named_steps["model"]

    assert isinstance(
        estimator,
        RandomForestRegressor,
    )

    assert estimator.n_estimators == 300
    assert estimator.max_depth == 12
    assert estimator.min_samples_split == 10
    assert estimator.min_samples_leaf == 5
    assert estimator.max_features == "sqrt"
    assert estimator.bootstrap is True
    assert estimator.random_state == 42


def test_unsupported_algorithm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsupported regression algorithms."""

    config = load_config()

    config["modeling"]["clv_regression"][
        "algorithm"
    ] = "unsupported_model"

    monkeypatch.setattr(
        clv_regression,
        "load_config",
        lambda: config,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported CLV regression algorithm",
    ):
        build_clv_regressor()


def test_regressor_compatibility() -> None:
    """Verify regressor and clone compatibility."""

    model = build_clv_regressor()

    assert is_regressor(model)

    assert is_regressor(clone(model))


def test_predictions(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify continuous regression predictions."""

    X, y = model_data

    model = build_clv_regressor().fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (len(X),)

    assert np.isfinite(predictions).all()


def test_negative_targets(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify support for negative monetary targets."""

    X, y = model_data

    y = -y.abs()

    model = build_clv_regressor().fit(X, y)

    predictions = model.predict(X)

    assert np.isfinite(predictions).all()

    assert np.all(predictions <= 0)


def test_zero_targets(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify support for zero monetary targets."""

    X, y = model_data

    y = y.copy()

    y.iloc[:] = 0.0

    model = build_clv_regressor().fit(X, y)

    predictions = model.predict(X)

    assert np.isfinite(predictions).all()

    assert np.allclose(predictions, 0.0)


def test_reproducibility(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify reproducible model predictions."""

    X, y = model_data

    first = build_clv_regressor().fit(X, y)

    second = build_clv_regressor().fit(X, y)

    assert np.allclose(
        first.predict(X),
        second.predict(X),
    )


def test_unknown_country(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify inference with an unseen country."""

    X, y = model_data

    model = build_clv_regressor().fit(X, y)

    sample = X.iloc[:5].copy()

    sample["country"] = "Unseen Country"

    predictions = model.predict(sample)

    assert predictions.shape == (5,)

    assert np.isfinite(predictions).all()


def test_cross_validation(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify regression cross-validation compatibility."""

    X, y = model_data

    model = build_clv_regressor().set_params(
        model__n_estimators=20,
    )

    cv = KFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="r2",
        error_score="raise",
    )

    assert len(scores) == 3

    assert np.isfinite(scores).all()


def test_persistence(
    model_data: tuple[pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    """Verify saved regression model predictions."""

    X, y = model_data

    model = build_clv_regressor().fit(X, y)

    path = tmp_path / "clv_regression.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    assert isinstance(
        restored.named_steps["model"],
        ExtraTreesRegressor,
    )

    assert np.allclose(
        model.predict(X),
        restored.predict(X),
    )