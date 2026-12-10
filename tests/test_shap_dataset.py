"""Tests for SHAP model and feature preparation."""

import numpy as np
import pytest

from scipy.special import expit

from src.explainability.shap_dataset import (
    validate_feature_names,
    validate_predictions,
    load_selected_model,
)


def test_exact_feature_names() -> None:
    """Accept identical feature names."""

    validate_feature_names(
        ["numeric__recency_days", "numeric__frequency"],
        ["numeric__recency_days", "numeric__frequency"],
    )


def test_normalized_country_names() -> None:
    """Accept LightGBM space normalization."""

    validate_feature_names(
        ["country__country_United Kingdom"],
        ["country__country_United_Kingdom"],
    )


@pytest.mark.parametrize(
    "features,model_features",
    [
        ([], []),
        (["a"], ["a", "b"]),
        (["a", "a"], ["a", "a"]),
        (["a b", "a_b"], ["a_b", "a_b"]),
        (["a", "b"], ["b", "a"]),
        (["a"], ["different"]),
        ([""], [""]),
        (["a"], [""]),
        ([None], ["a"]),
    ],
)
def test_invalid_feature_names(
    features: list,
    model_features: list,
) -> None:
    """Reject invalid or misaligned feature names."""

    with pytest.raises(ValueError):
        validate_feature_names(
            features,
            model_features,
        )


def test_prediction_consistency() -> None:
    """Accept numerically consistent predictions."""

    raw = np.array([-2.0, 0.0, 2.0])
    probabilities = expit(raw)

    validate_predictions(
        probabilities,
        probabilities.copy(),
        raw,
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "probabilities,classifier,raw",
    [
        ([0.5], [0.7], [0.0]),
        ([0.5], [0.5], [2.0]),
        ([np.nan], [0.5], [0.0]),
        ([0.5], [np.inf], [0.0]),
        ([0.5], [0.5], [np.inf]),
        ([-0.1], [-0.1], [0.0]),
        ([1.1], [1.1], [0.0]),
        ([0.5, 0.6], [0.5], [0.0]),
        ([], [], []),
        ([[0.5]], [[0.5]], [[0.0]]),
    ],
)
def test_invalid_predictions(
    probabilities: list,
    classifier: list,
    raw: list,
) -> None:
    """Reject invalid prediction values and dimensions."""

    with pytest.raises(ValueError):
        validate_predictions(
            np.asarray(probabilities),
            np.asarray(classifier),
            np.asarray(raw),
            atol=1e-6,
            rtol=1e-6,
        )


def test_missing_selection_metadata(tmp_path) -> None:
    """Reject a missing model selection artifact."""

    with pytest.raises(FileNotFoundError):
        load_selected_model(tmp_path)