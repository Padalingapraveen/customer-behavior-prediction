"""Tests for anomaly threshold calibration and customer scoring."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from src.models import autoencoder_scoring as scoring
from src.models.autoencoder_dataset import (
    get_autoencoder_features,
)
from src.models.autoencoder_training import (
    AutoencoderValidationResult,
    summarize_reconstruction_errors,
)


def make_result(
    errors,
    customer_ids=None,
):
    """Create consistent synthetic reconstruction results."""

    errors = np.asarray(
        errors,
        dtype=np.float64,
    )

    if customer_ids is None:
        customer_ids = tuple(
            range(1, len(errors) + 1)
        )

    feature_errors = np.repeat(
        errors[:, None],
        len(get_autoencoder_features()),
        axis=1,
    )

    return AutoencoderValidationResult(
        loss=float(errors.mean()),
        customer_ids=customer_ids,
        reconstruction_errors=errors,
        feature_errors=feature_errors,
        metrics=summarize_reconstruction_errors(
            errors
        ),
    )


@pytest.fixture
def validation():
    """Provide 100 consistent customer errors."""

    return make_result(
        np.arange(1, 101)
    )


@pytest.fixture
def threshold(validation):
    """Provide a calibrated validation threshold."""

    return scoring.calibrate_threshold(
        validation
    )


def test_threshold_calibration(
    validation,
):
    result = scoring.calibrate_threshold(
        validation
    )

    assert result.method == "percentile"
    assert result.percentile == 95.0
    assert result.value == pytest.approx(95.05)
    assert result.calibration_partition == "validation"
    assert result.calibration_customers == 100


def test_threshold_immutable(threshold):
    with pytest.raises(FrozenInstanceError):
        threshold.value = 100.0


@pytest.mark.parametrize(
    "value",
    [0, 100, -1, 101, True, None, "95", np.nan, np.inf],
)
def test_invalid_percentile(value):
    with pytest.raises(ValueError):
        scoring.validate_percentile(value)


@pytest.mark.parametrize(
    "value",
    [1, 50, 95.0, 99.9],
)
def test_valid_percentile(value):
    scoring.validate_percentile(value)


@pytest.mark.parametrize(
    "partition",
    ["train", "test", "unknown"],
)
def test_invalid_calibration_partition(
    validation,
    partition,
):
    with pytest.raises(ValueError):
        scoring.calibrate_threshold(
            validation,
            partition=partition,
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("method", "unsupported"),
        ("percentile", 100),
        ("calibration_partition", "test"),
    ],
)
def test_invalid_threshold_configuration(
    validation,
    monkeypatch,
    key,
    value,
):
    config = scoring.load_config()

    config["modeling"]["autoencoder"][
        "threshold"
    ][key] = value

    monkeypatch.setattr(
        scoring,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        scoring.calibrate_threshold(
            validation
        )


@pytest.mark.parametrize(
    "errors",
    [
        np.array([]),
        np.array([[1.0, 2.0]]),
        np.array([-1.0]),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array(["1"]),
        np.array([True]),
    ],
)
def test_invalid_reconstruction_errors(errors):
    with pytest.raises(ValueError):
        scoring.validate_errors(errors)


def test_non_array_errors():
    with pytest.raises(TypeError):
        scoring.validate_errors([1.0, 2.0])


def test_valid_errors_are_copied():
    errors = np.array([1.0, 2.0])

    result = scoring.validate_errors(errors)

    assert result.dtype == np.float64

    result[0] = 100.0

    assert errors[0] == 1.0


def test_invalid_result_type():
    with pytest.raises(TypeError):
        scoring.validate_scoring_result(None)


def test_invalid_customer_id_container(
    validation,
):
    validation.customer_ids = list(
        validation.customer_ids
    )

    with pytest.raises(TypeError):
        scoring.validate_scoring_result(
            validation
        )


def test_customer_count_mismatch(
    validation,
):
    validation.customer_ids = (1, 2)

    with pytest.raises(ValueError):
        scoring.validate_scoring_result(
            validation
        )


@pytest.mark.parametrize(
    "customer_id",
    [0, -1, True, 1.5, "1", 2**63],
)
def test_invalid_customer_identifier(
    validation,
    customer_id,
):
    validation.customer_ids = (
        customer_id,
        *validation.customer_ids[1:],
    )

    with pytest.raises(ValueError):
        scoring.validate_scoring_result(
            validation
        )


def test_duplicate_customer_identifiers(
    validation,
):
    validation.customer_ids = (
        2,
        *validation.customer_ids[1:],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        scoring.validate_scoring_result(
            validation
        )


def test_non_array_feature_errors(
    validation,
):
    validation.feature_errors = (
        validation.feature_errors.tolist()
    )

    with pytest.raises(TypeError):
        scoring.validate_scoring_result(
            validation
        )


@pytest.mark.parametrize(
    "errors",
    [
        np.ones((100, 7)),
        np.ones((99, 8)),
        np.ones(100),
        np.full((100, 8), np.nan),
        np.full((100, 8), np.inf),
        np.full((100, 8), -1.0),
        np.full((100, 8), "invalid"),
    ],
)
def test_invalid_feature_errors(
    validation,
    errors,
):
    validation.feature_errors = errors

    with pytest.raises(ValueError):
        scoring.validate_scoring_result(
            validation
        )


def test_inconsistent_feature_errors(
    validation,
):
    validation.feature_errors[0, 0] += 10

    with pytest.raises(
        ValueError,
        match="errors disagree",
    ):
        scoring.validate_scoring_result(
            validation
        )


@pytest.mark.parametrize(
    "loss",
    [-1, True, "1", np.nan, np.inf],
)
def test_invalid_loss(
    validation,
    loss,
):
    validation.loss = loss

    with pytest.raises(ValueError):
        scoring.validate_scoring_result(
            validation
        )


def test_inconsistent_loss(
    validation,
):
    validation.loss += 10

    with pytest.raises(
        ValueError,
        match="loss and customer errors disagree",
    ):
        scoring.validate_scoring_result(
            validation
        )


def test_invalid_metrics_type(
    validation,
):
    validation.metrics = []

    with pytest.raises(TypeError):
        scoring.validate_scoring_result(
            validation
        )


def test_invalid_metric_schema(
    validation,
):
    validation.metrics.pop("mean_error")

    with pytest.raises(ValueError):
        scoring.validate_scoring_result(
            validation
        )


@pytest.mark.parametrize(
    "value",
    [-1, True, "invalid", np.nan, np.inf, 999.0],
)
def test_inconsistent_metric(
    validation,
    value,
):
    validation.metrics["mean_error"] = value

    with pytest.raises(ValueError):
        scoring.validate_scoring_result(
            validation
        )


def test_invalid_threshold_type(
    validation,
):
    with pytest.raises(TypeError):
        scoring.score_customers(
            validation,
            None,
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("method", "unknown"),
        ("percentile", 100),
        ("calibration_partition", "test"),
        ("value", -1),
        ("value", np.nan),
        ("value", np.inf),
        ("value", True),
        ("value", "1"),
        ("calibration_customers", 0),
        ("calibration_customers", -1),
        ("calibration_customers", True),
        ("calibration_customers", 1.5),
    ],
)
def test_invalid_threshold(
    threshold,
    key,
    value,
):
    invalid = replace(
        threshold,
        **{key: value},
    )

    with pytest.raises(ValueError):
        scoring.validate_threshold(invalid)


def test_feature_contributions():
    errors = np.array(
        [
            [1.0, 3.0],
            [2.0, 2.0],
            [0.0, 0.0],
        ]
    )

    result = scoring.calculate_feature_contributions(
        errors
    )

    expected = np.array(
        [
            [0.25, 0.75],
            [0.50, 0.50],
            [0.00, 0.00],
        ]
    )

    np.testing.assert_allclose(
        result,
        expected,
    )


def test_large_feature_contributions():
    errors = np.array(
        [[1e308, 1e308]]
    )

    result = scoring.calculate_feature_contributions(
        errors
    )

    np.testing.assert_allclose(
        result,
        [[0.5, 0.5]],
    )


def test_non_array_contributions():
    with pytest.raises(TypeError):
        scoring.calculate_feature_contributions(
            [[1, 2]]
        )


@pytest.mark.parametrize(
    "errors",
    [
        np.array([]),
        np.empty((0, 8)),
        np.empty((1, 0)),
        np.array([1.0, 2.0]),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[-1.0]]),
        np.array([["invalid"]]),
    ],
)
def test_invalid_feature_contributions(errors):
    with pytest.raises(ValueError):
        scoring.calculate_feature_contributions(
            errors
        )


def test_customer_scoring(
    validation,
    threshold,
):
    result = scoring.score_customers(
        validation,
        threshold,
    )

    assert len(result.scores) == 100
    assert result.summary["anomaly_count"] == 5
    assert result.summary["non_anomaly_count"] == 95

    assert result.summary[
        "anomaly_rate"
    ] == pytest.approx(0.05)

    assert result.scores.iloc[0][
        "customer_id"
    ] == 100

    assert result.scores[
        "reconstruction_error"
    ].is_monotonic_decreasing


def test_strict_threshold_comparison(
    threshold,
):
    threshold = replace(
        threshold,
        value=2.0,
    )

    result = scoring.score_customers(
        make_result([1, 2, 3]),
        threshold,
    )

    flags = result.scores.set_index(
        "customer_id"
    )["is_anomaly"]

    assert not flags.loc[1]
    assert not flags.loc[2]
    assert flags.loc[3]


def test_threshold_reuse(threshold):
    result = scoring.score_customers(
        make_result([1, 200]),
        threshold,
    )

    assert result.threshold == threshold

    assert result.summary[
        "anomaly_count"
    ] == 1

    assert result.summary[
        "customer_count"
    ] == 2


def test_deterministic_tie_ranking(
    threshold,
):
    result = scoring.score_customers(
        make_result(
            [3, 3, 3],
            customer_ids=(30, 10, 20),
        ),
        threshold,
    )

    assert result.scores[
        "customer_id"
    ].tolist() == [10, 20, 30]

    assert result.scores[
        "anomaly_rank"
    ].tolist() == [1, 2, 3]


def test_zero_error_customers():
    result = scoring.calibrate_and_score_validation(
        make_result([0, 0, 0])
    )

    assert result.threshold.value == 0
    assert result.summary["anomaly_count"] == 0

    assert result.scores[
        "dominant_feature"
    ].eq("none").all()

    assert result.scores[
        "dominant_feature_contribution"
    ].eq(0).all()


def test_equal_error_customers():
    result = scoring.calibrate_and_score_validation(
        make_result([2, 2, 2])
    )

    assert result.threshold.value == 2
    assert result.summary["anomaly_count"] == 0


def test_single_customer_calibration():
    result = scoring.calibrate_and_score_validation(
        make_result([2])
    )

    assert result.threshold.value == 2
    assert result.summary["customer_count"] == 1
    assert result.summary["anomaly_count"] == 0


def test_dominant_feature(
    threshold,
):
    result = make_result([1.0])

    result.feature_errors = np.array(
        [[0, 0, 0, 0, 8, 0, 0, 0]],
        dtype=np.float64,
    )

    scored = scoring.score_customers(
        result,
        threshold,
    )

    row = scored.scores.iloc[0]

    assert row["dominant_feature"] == "return_rate"

    assert row[
        "dominant_feature_contribution"
    ] == pytest.approx(1.0)


def test_dominant_feature_tie(
    validation,
    threshold,
):
    result = scoring.score_customers(
        validation,
        threshold,
    )

    assert result.scores[
        "dominant_feature"
    ].eq("monetary_total").all()


def test_feature_columns(
    validation,
    threshold,
):
    result = scoring.score_customers(
        validation,
        threshold,
    )

    for feature in get_autoencoder_features():

        assert (
            f"error_{feature}"
            in result.scores.columns
        )

        assert (
            f"contribution_{feature}"
            in result.scores.columns
        )

    assert result.scores.shape == (100, 23)


def test_feature_contribution_sums(
    validation,
    threshold,
):
    result = scoring.score_customers(
        validation,
        threshold,
    )

    columns = [
        f"contribution_{feature}"
        for feature in get_autoencoder_features()
    ]

    np.testing.assert_allclose(
        result.scores[columns].sum(axis=1),
        np.ones(100),
    )


def test_scoring_preserves_input(
    validation,
    threshold,
):
    original_errors = (
        validation.reconstruction_errors.copy()
    )

    original_features = (
        validation.feature_errors.copy()
    )

    original_metrics = validation.metrics.copy()

    scoring.score_customers(
        validation,
        threshold,
    )

    np.testing.assert_array_equal(
        original_errors,
        validation.reconstruction_errors,
    )

    np.testing.assert_array_equal(
        original_features,
        validation.feature_errors,
    )

    assert original_metrics == validation.metrics


def test_repeated_scoring(
    validation,
    threshold,
):
    first = scoring.score_customers(
        validation,
        threshold,
    )

    second = scoring.score_customers(
        validation,
        threshold,
    )

    pd.testing.assert_frame_equal(
        first.scores,
        second.scores,
    )

    assert first.summary == second.summary


def test_combined_calibration_and_scoring(
    validation,
):
    result = scoring.calibrate_and_score_validation(
        validation
    )

    assert result.threshold.value == pytest.approx(
        95.05
    )

    assert result.summary["anomaly_count"] == 5

    assert not result.scores.isna().any().any()

    assert result.scores[
        "customer_id"
    ].is_unique