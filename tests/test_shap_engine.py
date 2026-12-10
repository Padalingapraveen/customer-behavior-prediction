"""Unit tests for SHAP calculation and verification."""

import numpy as np
import pytest

from scipy.special import expit

from src.explainability.shap_engine import (
    validate_tolerance,
    normalize_shap_values,
    normalize_base_values,
    verify_shap_additivity,
    calculate_shap_explanations,
)


@pytest.mark.parametrize(
    "value",
    [1e-6, 0.001, 1, np.float64(0.01)],
)
def test_valid_tolerance(value: float) -> None:
    """Accept finite positive tolerances."""

    assert validate_tolerance(value) == float(value)


@pytest.mark.parametrize(
    "value",
    [0, -1, True, False, np.nan, np.inf, "0.1", None],
)
def test_invalid_tolerance(value: object) -> None:
    """Reject invalid tolerances."""

    with pytest.raises(ValueError):
        validate_tolerance(value)


def test_normalize_matrix() -> None:
    """Accept a two-dimensional SHAP matrix."""

    values = np.array([
        [0.1, 0.2],
        [-0.3, 0.4],
    ])

    result = normalize_shap_values(
        values,
        customer_count=2,
        feature_count=2,
    )

    np.testing.assert_array_equal(
        result,
        values,
    )

    assert result.dtype == np.float64
    assert result is not values


def test_normalize_binary_list() -> None:
    """Select positive-class SHAP values."""

    positive = np.array([
        [0.1, 0.2],
        [-0.3, 0.4],
    ])

    result = normalize_shap_values(
        [-positive, positive],
        customer_count=2,
        feature_count=2,
    )

    np.testing.assert_array_equal(
        result,
        positive,
    )


def test_normalize_three_dimensions() -> None:
    """Select the positive class from three dimensions."""

    positive = np.array([
        [0.1, 0.2],
        [-0.3, 0.4],
    ])

    values = np.stack(
        [-positive, positive],
        axis=-1,
    )

    result = normalize_shap_values(
        values,
        customer_count=2,
        feature_count=2,
    )

    np.testing.assert_array_equal(
        result,
        positive,
    )


@pytest.mark.parametrize(
    "values",
    [
        np.array([0.1, 0.2]),
        np.zeros((3, 2)),
        np.zeros((2, 3)),
        np.zeros((2, 2, 3)),
        np.zeros((2, 2, 2, 2)),
        np.array([[np.nan, 0], [0, 0]]),
        np.array([[np.inf, 0], [0, 0]]),
        np.array([["a", "b"], ["c", "d"]]),
        [np.zeros((2, 2))],
        [],
    ],
)
def test_invalid_shap_values(values: object) -> None:
    """Reject malformed SHAP outputs."""

    with pytest.raises(ValueError):
        normalize_shap_values(
            values,
            customer_count=2,
            feature_count=2,
        )


def test_invalid_shap_class() -> None:
    """Reject unsupported positive-class selection."""

    with pytest.raises(ValueError):
        normalize_shap_values(
            np.zeros((2, 2)),
            customer_count=2,
            feature_count=2,
            positive_class=0,
        )


@pytest.mark.parametrize(
    "customers,features",
    [(0, 2), (2, 0), (-1, 2)],
)
def test_invalid_shap_dimensions(
    customers: int,
    features: int,
) -> None:
    """Reject invalid expected dimensions."""

    with pytest.raises(ValueError):
        normalize_shap_values(
            np.zeros((2, 2)),
            customer_count=customers,
            feature_count=features,
        )


@pytest.mark.parametrize(
    "baseline",
    [
        0.25,
        np.array(0.25),
        np.array([0.25]),
        [-0.25, 0.25],
        np.array([-0.25, 0.25]),
    ],
)
def test_normalize_baseline(
    baseline: object,
) -> None:
    """Normalize supported baseline formats."""

    result = normalize_base_values(
        baseline,
        customer_count=3,
    )

    np.testing.assert_array_equal(
        result,
        np.full(3, 0.25),
    )


@pytest.mark.parametrize(
    "baseline",
    [
        np.nan,
        np.inf,
        "invalid",
        True,
        [],
        [1, 2, 3],
        [[0.25]],
    ],
)
def test_invalid_baseline(
    baseline: object,
) -> None:
    """Reject malformed baseline values."""

    with pytest.raises(ValueError):
        normalize_base_values(
            baseline,
            customer_count=3,
        )


def test_invalid_baseline_class() -> None:
    """Reject an unsupported baseline class."""

    with pytest.raises(ValueError):
        normalize_base_values(
            0.25,
            customer_count=3,
            positive_class=0,
        )


def test_invalid_baseline_customer_count() -> None:
    """Reject an empty baseline population."""

    with pytest.raises(ValueError):
        normalize_base_values(
            0.25,
            customer_count=0,
        )


def test_additivity_verification() -> None:
    """Verify exact raw and probability reconstruction."""

    values = np.array([
        [0.2, 0.3],
        [-0.4, 0.1],
    ])

    baseline = np.array([0.1, 0.1])

    raw = baseline + values.sum(axis=1)

    probabilities = expit(raw)

    (
        reconstructed_raw,
        reconstructed_probabilities,
        raw_error,
        probability_error,
    ) = verify_shap_additivity(
        values=values,
        base_values=baseline,
        raw_scores=raw,
        probabilities=probabilities,
        atol=1e-6,
        rtol=1e-6,
    )

    np.testing.assert_allclose(
        reconstructed_raw,
        raw,
    )

    np.testing.assert_allclose(
        reconstructed_probabilities,
        probabilities,
    )

    assert raw_error == 0.0
    assert probability_error == 0.0


def test_raw_score_mismatch() -> None:
    """Reject incorrect SHAP raw-score reconstruction."""

    with pytest.raises(
        ValueError,
        match="raw-score additivity",
    ):
        verify_shap_additivity(
            values=np.zeros((2, 2)),
            base_values=np.zeros(2),
            raw_scores=np.ones(2),
            probabilities=expit(np.ones(2)),
            atol=1e-6,
            rtol=1e-6,
        )


def test_probability_mismatch() -> None:
    """Reject inconsistent churn probabilities."""

    with pytest.raises(
        ValueError,
        match="probability reconstruction",
    ):
        verify_shap_additivity(
            values=np.zeros((2, 2)),
            base_values=np.zeros(2),
            raw_scores=np.zeros(2),
            probabilities=np.array([0.8, 0.8]),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.zeros((0, 2)),
        np.zeros((2, 0)),
        np.zeros((2, 2, 2)),
        [[0.1, 0.2]],
    ],
)
def test_invalid_additivity_matrix(
    values: object,
) -> None:
    """Reject invalid explanation matrices."""

    with pytest.raises(ValueError):
        verify_shap_additivity(
            values=values,
            base_values=np.zeros(2),
            raw_scores=np.zeros(2),
            probabilities=np.full(2, 0.5),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "baseline,raw,probabilities",
    [
        ([0], [0, 0], [0.5, 0.5]),
        ([0, 0], [0], [0.5, 0.5]),
        ([0, 0], [0, 0], [0.5]),
        ([np.nan, 0], [0, 0], [0.5, 0.5]),
        ([0, 0], [np.inf, 0], [0.5, 0.5]),
        ([0, 0], [0, 0], [np.nan, 0.5]),
        ([0, 0], [0, 0], [-0.1, 0.5]),
        ([0, 0], [0, 0], [1.1, 0.5]),
    ],
)
def test_invalid_additivity_arrays(
    baseline: list,
    raw: list,
    probabilities: list,
) -> None:
    """Reject misaligned or invalid numerical arrays."""

    with pytest.raises(ValueError):
        verify_shap_additivity(
            values=np.zeros((2, 2)),
            base_values=np.asarray(baseline),
            raw_scores=np.asarray(raw),
            probabilities=np.asarray(probabilities),
            atol=1e-6,
            rtol=1e-6,
        )


def test_nonfinite_shap_matrix() -> None:
    """Reject non-finite feature contributions."""

    with pytest.raises(ValueError):
        verify_shap_additivity(
            values=np.array([
                [np.nan, 0],
                [0, 0],
            ]),
            base_values=np.zeros(2),
            raw_scores=np.zeros(2),
            probabilities=np.full(2, 0.5),
            atol=1e-6,
            rtol=1e-6,
        )


def test_zero_contributions() -> None:
    """Verify predictions equal the baseline when SHAP is zero."""

    baseline = np.full(3, 0.75)

    result = verify_shap_additivity(
        values=np.zeros((3, 4)),
        base_values=baseline,
        raw_scores=baseline.copy(),
        probabilities=expit(baseline),
        atol=1e-6,
        rtol=1e-6,
    )

    assert result[2] == 0.0
    assert result[3] == 0.0


def test_invalid_prepared_data() -> None:
    """Reject unsupported explanation input objects."""

    with pytest.raises(TypeError):
        calculate_shap_explanations(None)