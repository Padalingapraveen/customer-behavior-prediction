"""Tests for training-only hyperparameter optimization."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.models import tuning
from src.models.dataset import get_predictor_columns
from src.models.random_forest import build_random_forest
from src.models.xgboost_model import build_xgboost
from src.utils.config import load_config
from src.models.knn_model import build_knn
from src.models.lightgbm_model import build_lightgbm

@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create reproducible customer predictors."""

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(150, len(get_predictor_columns())),
        ),
        columns=get_predictor_columns(),
    )

    X["country"] = "United Kingdom"

    X["engagement_score"] = 0.0

    y = (X["recency_days"] > 50).astype(int)

    return X, y


@pytest.fixture
def small_search(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Reduce search cost without changing project configuration."""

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

    return config


def test_random_forest_search_space() -> None:
    """Verify Random Forest parameter names."""

    space = tuning.get_search_space("random_forest")

    assert "model__n_estimators" in space
    assert "model__max_depth" in space
    assert "model__min_samples_leaf" in space


def test_xgboost_search_space() -> None:
    """Verify XGBoost parameter names."""

    space = tuning.get_search_space("xgboost")

    assert "model__learning_rate" in space
    assert "model__subsample" in space
    assert "model__colsample_bytree" in space


def test_unsupported_model() -> None:
    """Reject unsupported model names."""

    with pytest.raises(ValueError, match="Unsupported"):
        tuning.get_search_space("invalid_model")


def test_cross_validator() -> None:
    """Verify configured cross-validation."""

    cv = tuning.build_cross_validator()

    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.random_state == 42

@pytest.mark.parametrize(
    "name",
    [
        "random_forest",
        "xgboost",
        "lightgbm",
        "knn",
    ],
)
def test_hyperparameter_search(
    name: str,
    sample_data: tuple[pd.DataFrame, pd.Series],
    small_search: dict[str, Any],
) -> None:
    """Verify tuning and final estimator refitting."""

    X, y = sample_data

    model: Pipeline

    if name == "random_forest":
        model = build_random_forest()

    elif name == "xgboost":
        model = build_xgboost().set_params(
            model__n_estimators=20,
            model__early_stopping_rounds=5,
        )

    elif name == "lightgbm":
        model = build_lightgbm()

    else:
        model = build_knn()

    search = tuning.tune_model(
        name,
        model,
        X,
        y,
    )

    assert len(search.cv_results_["params"]) == 2

    assert 0 <= search.best_score_ <= 1

    assert search.best_params_

    probabilities = (
        search.best_estimator_.predict_proba(X)
    )

    assert probabilities.shape == (len(X), 2)

    assert np.isfinite(probabilities).all()

def test_lightgbm_search_space() -> None:
    """Verify LightGBM parameter names."""

    space = tuning.get_search_space("lightgbm")

    assert "model__n_estimators" in space
    assert "model__num_leaves" in space
    assert "model__learning_rate" in space


def test_knn_search_space() -> None:
    """Verify KNN parameter names."""

    space = tuning.get_search_space("knn")

    assert "model__n_neighbors" in space
    assert "model__weights" in space
    assert "model__p" in space