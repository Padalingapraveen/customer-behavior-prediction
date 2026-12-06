"""Tests for leakage-safe XGBoost training."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from src.models.dataset import get_predictor_columns
from src.models.xgboost_model import build_xgboost


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create synthetic binary classification data."""

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(200, len(get_predictor_columns())),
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


@pytest.fixture
def model() -> Pipeline:
    """Create a lightweight classifier for automated testing."""

    return build_xgboost().set_params(
        model__n_estimators=30,
        model__early_stopping_rounds=5,
    )


def test_classifier_compatibility(
    model: Pipeline,
) -> None:
    """Verify scikit-learn classifier compatibility."""

    assert is_classifier(model)
    assert is_classifier(clone(model))


def test_fit(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify model fitting."""

    X, y = sample_data

    model.fit(X, y)

    assert list(model.classes_) == [0, 1]


def test_early_stopping(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify boosting-round selection."""

    X, y = sample_data

    model.fit(X, y)

    fitted = model.named_steps["model"]

    assert 1 <= fitted.best_n_estimators_ <= 30

    assert fitted.best_n_estimators_ == (
        fitted.best_iteration_ + 1
    )

    assert fitted.model_.n_estimators == (
        fitted.best_n_estimators_
    )

    assert fitted.model_.early_stopping_rounds is None

    assert "validation_0" in (
        fitted.early_stopping_history_
    )


def test_internal_partition(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify internal early-stopping partition sizes."""

    X, y = sample_data

    model.fit(X, y)

    fitted = model.named_steps["model"]

    assert fitted.internal_training_size_ == 170
    assert fitted.internal_validation_size_ == 30


def test_final_training_reference(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify final preprocessing uses all supplied data."""

    X, y = sample_data

    model.fit(X, y)

    fitted = model.named_steps["model"]

    reference = fitted.preprocessor_.named_steps[
        "engagement"
    ].reference_

    assert len(reference) == len(X)


def test_probability_range(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify valid churn probabilities."""

    X, y = sample_data

    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_predictions(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify binary prediction output."""

    X, y = sample_data

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (len(X),)
    assert np.isin(predictions, [0, 1]).all()


def test_unknown_country(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify unseen country handling."""

    X, y = sample_data

    model.fit(X, y)

    unseen = X.iloc[[0]].copy()
    unseen["country"] = "Unknown Country"

    assert np.isfinite(
        model.predict_proba(unseen)
    ).all()


def test_cross_validation(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Verify compatibility with cross-validation."""

    X, y = sample_data

    scores = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring="roc_auc",
        error_score="raise",
    )

    assert len(scores) == 5
    assert np.isfinite(scores).all()


def test_persistence(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    """Verify saved XGBoost predictions."""

    X, y = sample_data

    model.fit(X, y)

    path = tmp_path / "xgboost.joblib"

    joblib.dump(model, path)

    restored = joblib.load(path)

    assert np.allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
    )


def test_unfitted_model(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Reject predictions before fitting."""

    X, _ = sample_data

    with pytest.raises(NotFittedError):
        model.named_steps["model"].predict_proba(X)


def test_single_class(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Reject single-class training labels."""

    X, _ = sample_data

    with pytest.raises(ValueError, match="binary classes"):
        model.fit(X, np.zeros(len(X)))


def test_invalid_validation_size(
    model: Pipeline,
    sample_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Reject invalid internal validation configuration."""

    X, y = sample_data

    model.set_params(model__validation_size=0)

    with pytest.raises(ValueError, match="validation size"):
        model.fit(X, y)