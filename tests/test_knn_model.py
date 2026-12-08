"""Unit tests for the KNN churn classifier."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.model_selection import cross_val_score

from src.models.dataset import get_predictor_columns
from src.models.knn_model import build_knn


@pytest.fixture
def model_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create synthetic customer features."""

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
    """Verify configured KNN parameters."""

    estimator = build_knn().named_steps["model"]

    assert estimator.n_neighbors == 15
    assert estimator.weights == "distance"
    assert estimator.p == 2


def test_classifier_compatibility() -> None:
    """Verify classifier and clone compatibility."""

    model = build_knn()

    assert is_classifier(model)

    assert is_classifier(clone(model))


def test_fit(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify successful KNN fitting."""

    X, y = model_data

    model = build_knn().fit(X, y)

    assert list(model.classes_) == [0, 1]


def test_probabilities(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify probability shape and range."""

    X, y = model_data

    model = build_knn().fit(X, y)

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


def test_numeric_scaling(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify standardization of numerical features."""

    X, y = model_data

    model = build_knn().fit(X, y)

    transformed = model.named_steps[
        "preprocessing"
    ].transform(X)

    count = len(get_predictor_columns())

    numeric = np.asarray(transformed)[:, :count]

    assert np.allclose(
        numeric.mean(axis=0),
        0,
        atol=1e-10,
    )


def test_unknown_country(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify predictions for an unseen country."""

    X, y = model_data

    model = build_knn().fit(X, y)

    sample = X.iloc[:5].copy()

    sample["country"] = "Unseen Country"

    predictions = model.predict(sample)

    assert predictions.shape == (5,)

    assert set(predictions).issubset({0, 1})


def test_cross_validation(
    model_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify KNN cross-validation compatibility."""

    X, y = model_data

    scores = cross_val_score(
        build_knn(),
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
    """Verify saved model predictions."""

    X, y = model_data

    model = build_knn().fit(X, y)

    path = tmp_path / "knn.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    assert np.allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
    )