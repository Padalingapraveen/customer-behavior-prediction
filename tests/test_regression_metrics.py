"""Tests for CLV regression evaluation metrics."""

import numpy as np
import pytest

from src.models.regression_metrics import evaluate_regression


def test_perfect_predictions() -> None:
    """Verify metrics for perfect predictions."""

    actual = np.array([100, 200, 300])

    result = evaluate_regression(
        actual,
        actual.copy(),
    )

    assert result["mae"] == 0.0
    assert result["rmse"] == 0.0
    assert result["r2"] == 1.0


def test_known_metrics() -> None:
    """Verify metrics against manually calculated values."""

    actual = np.array([100, 200, 300])

    predicted = np.array([110, 190, 310])

    result = evaluate_regression(
        actual,
        predicted,
    )

    assert result["mae"] == pytest.approx(10.0)

    assert result["rmse"] == pytest.approx(10.0)

    assert result["r2"] == pytest.approx(0.985)


def test_negative_r2() -> None:
    """Preserve negative R-squared values."""

    actual = np.array([100, 200, 300])

    predicted = np.array([1000, 1000, 1000])

    result = evaluate_regression(
        actual,
        predicted,
    )

    assert result["r2"] < 0


def test_negative_monetary_values() -> None:
    """Support negative net spending values."""

    actual = np.array([-100, 0, 100])

    predicted = np.array([-90, 10, 90])

    result = evaluate_regression(
        actual,
        predicted,
    )

    assert result["mae"] == pytest.approx(10.0)

    assert result["rmse"] == pytest.approx(10.0)


def test_empty_inputs() -> None:
    """Reject empty regression inputs."""

    with pytest.raises(
        ValueError,
        match="At least two",
    ):
        evaluate_regression(
            np.array([]),
            np.array([]),
        )


def test_single_observation() -> None:
    """Reject a single regression observation."""

    with pytest.raises(
        ValueError,
        match="At least two",
    ):
        evaluate_regression(
            np.array([100]),
            np.array([110]),
        )


def test_mismatched_lengths() -> None:
    """Reject inputs of different lengths."""

    with pytest.raises(
        ValueError,
        match="lengths do not match",
    ):
        evaluate_regression(
            np.array([100, 200, 300]),
            np.array([100, 200]),
        )


def test_invalid_dimensions() -> None:
    """Reject multidimensional regression inputs."""

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        evaluate_regression(
            np.array([[100], [200]]),
            np.array([100, 200]),
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_actual(value: float) -> None:
    """Reject non-finite actual values."""

    with pytest.raises(
        ValueError,
        match="Actual values contain non-finite",
    ):
        evaluate_regression(
            np.array([100, value, 300]),
            np.array([100, 200, 300]),
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_prediction(value: float) -> None:
    """Reject non-finite predictions."""

    with pytest.raises(
        ValueError,
        match="Predictions contain non-finite",
    ):
        evaluate_regression(
            np.array([100, 200, 300]),
            np.array([100, value, 300]),
        )


def test_constant_actual() -> None:
    """Reject undefined R-squared evaluation."""

    with pytest.raises(
        ValueError,
        match="non-constant actual",
    ):
        evaluate_regression(
            np.array([100, 100, 100]),
            np.array([90, 100, 110]),
        )