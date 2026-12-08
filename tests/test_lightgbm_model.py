"""Unit tests for the LightGBM churn classifier."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.model_selection import cross_val_score

from src.models.dataset import get_predictor_columns
from src.models.lightgbm_model import build_lightgbm


@pytest.fixture
def model_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create synthetic classification data."""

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

    y = (X["recency_days"] > 50).astype(int)

    return X, y


def test_configuration() -> None:
    """Verify configured model parameters."""

    model = build_lightgbm()

    estimator = model.named_steps["model"]

    assert estimator.n_estimators == 200
    assert estimator.num_leaves == 31
    assert estimator.max_depth == 6
    assert estimator.random_state == 42


def test_classifier_compatibility() -> None:
    """Verify scikit-learn classifier compatibility."""

    model = build_lightgbm()

    assert is_classifier(model)

    assert is_classifier(clone(model))


def test_fit(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify successful model fitting."""

    X, y = model_data

    model = build_lightgbm()

    model.fit(X, y)

    assert list(model.classes_) == [0, 1]


def test_probabilities(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify valid class probabilities."""

    X, y = model_data

    model = build_lightgbm().fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)

    assert np.isfinite(probabilities).all()

    assert np.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    )

    assert np.allclose(
        probabilities.sum(axis=1),
        1,
    )


def test_named_preprocessing(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify consistent named preprocessing output."""

    X, y = model_data

    model = build_lightgbm().fit(X, y)

    transformed = model.named_steps[
        "preprocessing"
    ].transform(X)

    assert isinstance(transformed, pd.DataFrame)

    assert transformed.columns.is_unique

    assert transformed.shape[0] == len(X)


def test_unknown_country(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify inference for an unseen country."""

    X, y = model_data

    model = build_lightgbm().fit(X, y)

    sample = X.iloc[:5].copy()

    sample["country"] = "Unseen Country"

    probabilities = model.predict_proba(sample)

    assert probabilities.shape == (5, 2)

    assert np.isfinite(probabilities).all()


def test_cross_validation(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify cross-validation compatibility."""

    X, y = model_data

    model = build_lightgbm().set_params(
        model__n_estimators=20,
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=3,
        scoring="roc_auc",
        error_score="raise",
    )

    assert len(scores) == 3

    assert np.isfinite(scores).all()


def test_persistence(
    model_data: tuple[pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    """Verify serialization and restored predictions."""

    X, y = model_data

    model = build_lightgbm().fit(X, y)

    path = tmp_path / "lightgbm.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    assert np.allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
    )