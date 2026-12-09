"""Tests for leakage-safe purchase timing baselines."""

import numpy as np
import pytest

from src.models.lstm_baselines import (
    TimingBaselines,
    compare_timing_models,
    evaluate_timing_baselines,
    fit_timing_baselines,
    predict_timing_baseline,
    validate_timing_targets,
)


@pytest.fixture
def training_targets():
    return np.array(
        [5.0, 10.0, 15.0, 20.0, 80.0]
    )


@pytest.fixture
def baselines(training_targets):
    return fit_timing_baselines(
        training_targets
    )


def test_mean_baseline(baselines):
    assert baselines.mean_days == 26.0


def test_median_baseline(baselines):
    assert baselines.median_days == 15.0


def test_training_customer_count(baselines):
    assert baselines.training_customers == 5


def test_mean_predictions(baselines):
    predictions = predict_timing_baseline(
        baselines,
        3,
        "mean",
    )

    np.testing.assert_array_equal(
        predictions,
        [26.0, 26.0, 26.0],
    )


def test_median_predictions(baselines):
    predictions = predict_timing_baseline(
        baselines,
        3,
        "median",
    )

    np.testing.assert_array_equal(
        predictions,
        [15.0, 15.0, 15.0],
    )


def test_prediction_dtype(baselines):
    predictions = predict_timing_baseline(
        baselines,
        3,
        "mean",
    )

    assert predictions.dtype == np.float64


def test_known_baseline_metrics(baselines):
    actual = np.array(
        [10.0, 20.0, 30.0]
    )

    results = evaluate_timing_baselines(
        baselines,
        actual,
    )

    assert results["mean"]["mae"] == (
        pytest.approx(26 / 3)
    )

    assert results["median"]["mae"] == (
        pytest.approx(25 / 3)
    )


def test_validation_does_not_refit(baselines):
    first = evaluate_timing_baselines(
        baselines,
        np.array([1.0, 2.0, 3.0]),
    )

    second = evaluate_timing_baselines(
        baselines,
        np.array([80.0, 85.0, 89.0]),
    )

    assert first != second

    assert baselines.mean_days == 26.0

    assert baselines.median_days == 15.0

    assert baselines.training_customers == 5


def test_training_input_unchanged(
    training_targets,
):
    original = training_targets.copy()

    fit_timing_baselines(
        training_targets
    )

    np.testing.assert_array_equal(
        original,
        training_targets,
    )


def test_zero_day_target():
    baselines = fit_timing_baselines(
        np.array([0.0, 10.0, 20.0])
    )

    assert baselines.mean_days == 10.0


def test_constant_training_targets():
    baselines = fit_timing_baselines(
        np.array([15.0, 15.0, 15.0])
    )

    assert baselines.mean_days == 15.0

    assert baselines.median_days == 15.0


@pytest.mark.parametrize(
    "targets",
    [
        np.array([]),
        np.array([[10.0, 20.0]]),
        np.array([10.0, np.nan]),
        np.array([10.0, np.inf]),
        np.array([10.0, -np.inf]),
        np.array([10.0, -1.0]),
        np.array([10.0, 90.0]),
    ],
)
def test_invalid_timing_targets(targets):
    with pytest.raises(ValueError):

        validate_timing_targets(targets)


@pytest.mark.parametrize(
    "count",
    [0, -1, True, 1.5],
)
def test_invalid_sample_count(
    baselines,
    count,
):
    with pytest.raises(ValueError):

        predict_timing_baseline(
            baselines,
            count,
            "mean",
        )


def test_invalid_strategy(baselines):
    with pytest.raises(ValueError):

        predict_timing_baseline(
            baselines,
            3,
            "unknown",
        )


def test_invalid_baseline_type():
    with pytest.raises(TypeError):

        predict_timing_baseline(
            {},
            3,
            "mean",
        )


def test_invalid_baseline_count():
    baselines = TimingBaselines(
        mean_days=20.0,
        median_days=15.0,
        training_customers=0,
    )

    with pytest.raises(ValueError):

        predict_timing_baseline(
            baselines,
            3,
            "mean",
        )


def test_invalid_baseline_constant():
    baselines = TimingBaselines(
        mean_days=100.0,
        median_days=15.0,
        training_customers=5,
    )

    with pytest.raises(ValueError):

        predict_timing_baseline(
            baselines,
            3,
            "mean",
        )


def test_model_comparison(baselines):
    actual = np.array(
        [10.0, 20.0, 30.0]
    )

    results = compare_timing_models(
        baselines,
        actual,
        actual.copy(),
    )

    assert set(results) == {
        "mean",
        "median",
        "lstm",
    }

    assert results["lstm"]["mae"] == 0.0

    assert results["lstm"]["rmse"] == 0.0

    assert results["lstm"]["r2"] == 1.0


@pytest.mark.parametrize(
    "predictions",
    [
        np.array([10.0, 20.0]),
        np.array([[10.0, 20.0, 30.0]]),
        np.array([10.0, np.nan, 30.0]),
        np.array([10.0, -1.0, 30.0]),
        np.array([10.0, 91.0, 30.0]),
    ],
)
def test_invalid_model_predictions(
    baselines,
    predictions,
):
    with pytest.raises(ValueError):

        compare_timing_models(
            baselines,
            np.array([10.0, 20.0, 30.0]),
            predictions,
        )


def test_constant_evaluation_targets(baselines):
    with pytest.raises(
        ValueError,
        match="non-constant actual",
    ):

        evaluate_timing_baselines(
            baselines,
            np.array([20.0, 20.0, 20.0]),
        )


def test_negative_r2_preserved(baselines):
    results = compare_timing_models(
        baselines,
        np.array([1.0, 2.0, 3.0]),
        np.array([80.0, 80.0, 80.0]),
    )

    assert results["lstm"]["r2"] < 0