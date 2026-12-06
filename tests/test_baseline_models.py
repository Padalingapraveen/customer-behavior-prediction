"""Tests for baseline churn model pipelines."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from src.models.dataset import get_predictor_columns
from src.models.decision_tree import build_decision_tree
from src.models.logistic_regression import (
    build_logistic_regression,
)


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create reproducible synthetic customer features."""

    rng = np.random.default_rng(42)

    n = 100

    X = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(n, len(get_predictor_columns())),
        ),
        columns=get_predictor_columns(),
    )

    X["country"] = rng.choice(
        ["United Kingdom", "France", "Germany"],
        size=n,
    )

    X["engagement_score"] = 0.0

    y = (
        X["recency_days"] > 50
    ).astype(int)

    return X, y


@pytest.fixture(
    params=[
        build_logistic_regression,
        build_decision_tree,
    ],
    ids=[
        "logistic_regression",
        "decision_tree",
    ],
)
def model(request: pytest.FixtureRequest) -> Pipeline:
    """Provide each baseline pipeline."""
    return request.param()


def test_model_fit(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    model.fit(X, y)

    assert list(model.classes_) == [0, 1]


def test_prediction_shape(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (len(X),)


def test_probability_shape(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)


def test_probability_range(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_model_reproducibility(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    first = clone(model).fit(X, y)

    second = clone(model).fit(X, y)

    assert np.allclose(
        first.predict_proba(X),
        second.predict_proba(X),
    )


def test_model_persistence(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    X, y = sample_data

    model.fit(X, y)

    path = tmp_path / "baseline.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    assert np.allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
    )


def test_cross_validation(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
        error_score="raise",
    )

    assert len(scores) == 5

    assert np.isfinite(scores).all()

    assert ((scores >= 0) & (scores <= 1)).all()


def test_unknown_country_prediction(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = sample_data

    model.fit(X, y)

    unseen = X.iloc[[0]].copy()

    unseen["country"] = "Unseen Country"

    probabilities = model.predict_proba(unseen)

    assert probabilities.shape == (1, 2)

    assert np.isfinite(probabilities).all()


def test_logistic_configuration() -> None:
    model = build_logistic_regression()

    assert model.named_steps["model"].max_iter == 2000

    assert model.named_steps["model"].random_state == 42


def test_tree_configuration() -> None:
    model = build_decision_tree()

    assert model.named_steps["model"].max_depth == 5

    assert model.named_steps["model"].min_samples_leaf == 5