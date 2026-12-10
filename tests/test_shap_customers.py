"""Tests for deterministic representative customer selection."""

from dataclasses import replace

import numpy as np
import pytest

from scipy.special import expit, logit

from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.explainability.shap_customers import (
    select_customer_indices,
    select_representative_customers,
    validate_customer_result,
    validate_threshold,
    validate_vector,
)


@pytest.fixture
def explanation() -> ShapExplanationResult:
    """Create consistent synthetic customer explanations."""

    probabilities = np.array([
        0.12,
        0.90,
        0.49,
        0.55,
        0.30,
    ])

    raw = logit(probabilities)

    baseline = np.full(5, 0.3)

    values = np.column_stack((
        raw - baseline,
        np.zeros(5),
    ))

    return ShapExplanationResult(
        customer_ids=(
            1001, 1002, 1003, 1004, 1005
        ),
        feature_names=(
            "numeric__recency_days",
            "numeric__frequency",
        ),
        values=values,
        base_values=baseline,
        feature_values=np.array([
            [10.0, 5.0],
            [90.0, 1.0],
            [40.0, 3.0],
            [50.0, 2.0],
            [20.0, 4.0],
        ]),
        raw_scores=raw,
        probabilities=probabilities,
        reconstructed_raw_scores=raw.copy(),
        reconstructed_probabilities=expit(raw),
        max_additivity_error=0.0,
        max_probability_error=0.0,
    )


@pytest.mark.parametrize(
    "threshold",
    [0.1, 0.5, 0.9],
)
def test_valid_threshold(threshold: float) -> None:
    """Accept valid classification thresholds."""

    assert validate_threshold(
        threshold
    ) == threshold


@pytest.mark.parametrize(
    "threshold",
    [
        0,
        1,
        -0.1,
        1.1,
        True,
        "0.5",
        np.nan,
        np.inf,
        None,
    ],
)
def test_invalid_threshold(threshold: object) -> None:
    """Reject invalid classification thresholds."""

    with pytest.raises(ValueError):
        validate_threshold(threshold)


def test_valid_vector() -> None:
    """Normalize a valid numerical vector."""

    values = np.array([1, 2, 3])

    result = validate_vector(
        values,
        3,
        "Test",
    )

    assert result.dtype == np.float64

    np.testing.assert_array_equal(
        result,
        [1.0, 2.0, 3.0],
    )


@pytest.mark.parametrize(
    "values",
    [
        [1, 2, 3],
        np.zeros((3, 1)),
        np.zeros(2),
        np.array(["a", "b", "c"]),
        np.array([1, np.nan, 3]),
        np.array([1, np.inf, 3]),
    ],
)
def test_invalid_vector(values: object) -> None:
    """Reject invalid customer vectors."""

    with pytest.raises(ValueError):
        validate_vector(
            values,
            3,
            "Test",
        )


def test_customer_selection(
    explanation: ShapExplanationResult,
) -> None:
    """Select the expected representative customers."""

    result = select_customer_indices(
        explanation.probabilities,
        explanation.customer_ids,
        0.5,
    )

    assert result == {
        "low_risk": 0,
        "high_risk": 1,
        "borderline": 2,
    }


def test_probability_ties() -> None:
    """Break probability ties using customer IDs."""

    result = select_customer_indices(
        np.array([
            0.1, 0.1, 0.9, 0.9, 0.5, 0.5
        ]),
        (20, 10, 40, 30, 60, 50),
        0.5,
    )

    assert result == {
        "low_risk": 1,
        "high_risk": 3,
        "borderline": 5,
    }


def test_distinct_selection() -> None:
    """Prevent borderline selection from duplicating extremes."""

    result = select_customer_indices(
        np.array([0.49, 0.8, 0.9]),
        (1, 2, 3),
        0.5,
    )

    assert result == {
        "low_risk": 0,
        "high_risk": 2,
        "borderline": 1,
    }


def test_custom_threshold() -> None:
    """Use the supplied model classification threshold."""

    result = select_customer_indices(
        np.array([0.1, 0.4, 0.7, 0.9]),
        (1, 2, 3, 4),
        0.7,
    )

    assert result["borderline"] == 2


@pytest.mark.parametrize(
    "probabilities,customer_ids",
    [
        (np.array([0.1, 0.9]), (1, 2)),
        (np.array([0.1, 0.5, 0.9]), (1, 1, 3)),
        (np.array([0.1, 0.5, 0.9]), (0, 2, 3)),
        (np.array([0.1, 0.5, 0.9]), (True, 2, 3)),
        (np.array([0.1, 0.5, 0.9]), (1.5, 2, 3)),
        (np.array([-0.1, 0.5, 0.9]), (1, 2, 3)),
        (np.array([0.1, 0.5, 1.1]), (1, 2, 3)),
        (np.array([0.1, 0.2, 0.3]), (1, 2, 3)),
        (np.array([0.6, 0.7, 0.9]), (1, 2, 3)),
    ],
)
def test_invalid_selection(
    probabilities: np.ndarray,
    customer_ids: tuple,
) -> None:
    """Reject invalid representative selection inputs."""

    with pytest.raises(ValueError):
        select_customer_indices(
            probabilities,
            customer_ids,
            0.5,
        )


def test_valid_customer_result(
    explanation: ShapExplanationResult,
) -> None:
    """Accept consistent SHAP customer explanations."""

    validate_customer_result(explanation)


@pytest.mark.parametrize(
    "field",
    [
        "probabilities",
        "base_values",
        "raw_scores",
        "reconstructed_raw_scores",
        "reconstructed_probabilities",
    ],
)
def test_invalid_result_vectors(
    explanation: ShapExplanationResult,
    field: str,
) -> None:
    """Reject misaligned customer explanation vectors."""

    result = replace(
        explanation,
        **{field: np.zeros(2)},
    )

    with pytest.raises(ValueError):
        validate_customer_result(result)


@pytest.mark.parametrize(
    "field",
    [
        "probabilities",
        "base_values",
        "raw_scores",
        "reconstructed_raw_scores",
        "reconstructed_probabilities",
    ],
)
def test_inconsistent_result(
    explanation: ShapExplanationResult,
    field: str,
) -> None:
    """Reject inconsistent prediction reconstruction."""

    result = replace(
        explanation,
        **{field: np.zeros(5)},
    )

    with pytest.raises(ValueError):
        validate_customer_result(result)


def test_customer_table(
    explanation: ShapExplanationResult,
) -> None:
    """Verify the representative customer output schema."""

    customers = select_representative_customers(
        explanation,
        0.5,
    )

    assert customers.shape == (3, 15)

    assert customers["risk_type"].tolist() == [
        "low_risk",
        "high_risk",
        "borderline",
    ]

    assert customers["customer_id"].tolist() == [
        1001, 1002, 1003
    ]

    assert customers["predicted_class"].tolist() == [
        0, 1, 0
    ]

    assert customers["customer_id"].is_unique

    np.testing.assert_allclose(
        customers["churn_probability"],
        [0.12, 0.90, 0.49],
    )

    np.testing.assert_allclose(
        customers["distance_to_threshold"],
        [0.38, 0.40, 0.01],
    )

    np.testing.assert_allclose(
        customers["probability_difference"],
        0.0,
        atol=1e-12,
    )

    for column in (
        "customer_id",
        "row_index",
        "predicted_class",
    ):
        assert customers[column].dtype == np.int64


def test_dominant_feature(
    explanation: ShapExplanationResult,
) -> None:
    """Identify the largest absolute SHAP contribution."""

    customers = select_representative_customers(
        explanation,
        0.5,
    )

    assert (
        customers["dominant_feature"]
        == "numeric__recency_days"
    ).all()


def test_deterministic_selection(
    explanation: ShapExplanationResult,
) -> None:
    """Return identical selections on repeated execution."""

    first = select_representative_customers(
        explanation,
        0.5,
    )

    second = select_representative_customers(
        explanation,
        0.5,
    )

    assert first.equals(second)


def test_input_preservation(
    explanation: ShapExplanationResult,
) -> None:
    """Preserve the original explanation arrays."""

    before = explanation.values.copy()

    select_representative_customers(
        explanation,
        0.5,
    )

    np.testing.assert_array_equal(
        explanation.values,
        before,
    )


def test_csv_roundtrip(
    explanation: ShapExplanationResult,
    tmp_path,
) -> None:
    """Preserve the customer table during CSV serialization."""

    import pandas as pd

    customers = select_representative_customers(
        explanation,
        0.5,
    )

    path = tmp_path / "customers.csv"

    customers.to_csv(
        path,
        index=False,
    )

    restored = pd.read_csv(
        path,
        float_precision="round_trip",
    )

    pd.testing.assert_frame_equal(
        customers,
        restored,
        check_dtype=True,
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )