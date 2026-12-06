"""Tests for the Random Forest churn classifier."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.models.dataset import get_predictor_columns
from src.models.random_forest import build_random_forest


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create reproducible synthetic customer features."""

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(120, len(get_predictor_columns())),
        ),
        columns=get_predictor_columns(),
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

    model = build_random_forest().named_steps["model"]

    assert model.n_estimators == 200
    assert model.max_depth == 10
    assert model.min_samples_leaf == 5
    assert model.random_state == 42


def test_model_fit(
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify model training."""

    X, y = sample_data

    model = build_random_forest().fit(X, y)

    assert list(model.classes_) == [0, 1]


def test_probabilities(
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify valid binary probabilities."""

    X, y = sample_data

    model = build_random_forest().fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_reproducibility(
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify deterministic training."""

    X, y = sample_data

    first = build_random_forest().fit(X, y)

    second = clone(first).fit(X, y)

    assert np.allclose(
        first.predict_proba(X),
        second.predict_proba(X),
    )


def test_unknown_country(
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify predictions for unseen countries."""

    X, y = sample_data

    model = build_random_forest().fit(X, y)

    unseen = X.iloc[[0]].copy()
    unseen["country"] = "Unknown Country"

    assert np.isfinite(
        model.predict_proba(unseen)
    ).all()


def test_persistence(
    sample_data: tuple[pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    """Verify model serialization."""

    X, y = sample_data

    model = build_random_forest().fit(X, y)

    path = tmp_path / "random_forest.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    assert np.allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
    )