"""Threshold calibration and customer anomaly scoring."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from src.models.autoencoder_dataset import (
    get_autoencoder_features,
)
from src.models.autoencoder_training import (
    AutoencoderValidationResult,
    summarize_reconstruction_errors,
)
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class AutoencoderThreshold:
    """Store calibrated anomaly threshold information."""

    method: str
    percentile: float
    value: float
    calibration_partition: str
    calibration_customers: int


@dataclass
class AutoencoderScoringResult:
    """Store ranked customer anomaly scores and summary."""

    threshold: AutoencoderThreshold
    scores: pd.DataFrame
    summary: dict[str, int | float]


def validate_percentile(percentile: float) -> None:
    """Validate the configured threshold percentile."""

    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, Real)
        or not np.isfinite(percentile)
        or not 0 < percentile < 100
    ):
        raise ValueError(
            "Percentile must be finite and between 0 and 100."
        )


def validate_errors(
    errors: np.ndarray,
) -> np.ndarray:
    """Validate non-negative customer reconstruction errors."""

    if not isinstance(errors, np.ndarray):
        raise TypeError(
            "Reconstruction errors must be a NumPy array."
        )

    if errors.dtype.kind not in "iuf":
        raise ValueError(
            "Reconstruction errors must be numeric."
        )

    values = errors.astype(
        np.float64,
        copy=True,
    )

    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "Expected non-empty one-dimensional errors."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite reconstruction errors."
        )

    if np.any(values < 0):
        raise ValueError(
            "Reconstruction errors cannot be negative."
        )

    return values


def validate_scoring_result(
    result: AutoencoderValidationResult,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate customer alignment and reconstruction consistency."""

    if not isinstance(
        result,
        AutoencoderValidationResult,
    ):
        raise TypeError(
            "Expected AutoencoderValidationResult."
        )

    errors = validate_errors(
        result.reconstruction_errors
    )

    customer_ids = result.customer_ids

    if not isinstance(customer_ids, tuple):
        raise TypeError(
            "Customer identifiers must be a tuple."
        )

    if len(customer_ids) != len(errors):
        raise ValueError(
            "Customer and reconstruction error count mismatch."
        )

    if any(
        isinstance(customer_id, bool)
        or not isinstance(customer_id, int)
        or customer_id <= 0
        or customer_id >= 2**63
        for customer_id in customer_ids
    ):
        raise ValueError(
            "Invalid customer identifiers."
        )

    if len(set(customer_ids)) != len(customer_ids):
        raise ValueError(
            "Duplicate customer identifiers."
        )

    features = get_autoencoder_features()

    if not isinstance(
        result.feature_errors,
        np.ndarray,
    ):
        raise TypeError(
            "Feature errors must be a NumPy array."
        )

    if result.feature_errors.dtype.kind not in "iuf":
        raise ValueError(
            "Feature errors must be numeric."
        )

    feature_errors = result.feature_errors.astype(
        np.float64,
        copy=True,
    )

    expected_shape = (
        len(customer_ids),
        len(features),
    )

    if feature_errors.shape != expected_shape:
        raise ValueError(
            "Unexpected feature error dimensions."
        )

    if not np.isfinite(feature_errors).all():
        raise ValueError(
            "Non-finite feature reconstruction errors."
        )

    if np.any(feature_errors < 0):
        raise ValueError(
            "Feature reconstruction errors cannot be negative."
        )

    if not np.allclose(
        feature_errors.mean(axis=1),
        errors,
        rtol=1e-7,
        atol=1e-10,
    ):
        raise ValueError(
            "Customer and feature reconstruction errors disagree."
        )

    if (
        isinstance(result.loss, bool)
        or not isinstance(result.loss, Real)
        or not np.isfinite(result.loss)
        or result.loss < 0
    ):
        raise ValueError(
            "Invalid reconstruction loss."
        )

    if not np.isclose(
        result.loss,
        errors.mean(),
        rtol=1e-5,
        atol=1e-8,
    ):
        raise ValueError(
            "Reconstruction loss and customer errors disagree."
        )

    expected_metrics = summarize_reconstruction_errors(
        errors
    )

    if not isinstance(result.metrics, dict):
        raise TypeError(
            "Reconstruction metrics must be a dictionary."
        )

    if set(result.metrics) != set(expected_metrics):
        raise ValueError(
            "Invalid reconstruction metric schema."
        )

    for name, expected in expected_metrics.items():

        actual = result.metrics[name]

        if (
            isinstance(actual, bool)
            or not isinstance(actual, Real)
            or not np.isfinite(actual)
            or not np.isclose(
                actual,
                expected,
                rtol=1e-7,
                atol=1e-10,
            )
        ):
            raise ValueError(
                f"Inconsistent reconstruction metric: {name}"
            )

    return errors, feature_errors


def validate_threshold(
    threshold: AutoencoderThreshold,
) -> None:
    """Validate a calibrated threshold before scoring."""

    if not isinstance(
        threshold,
        AutoencoderThreshold,
    ):
        raise TypeError(
            "Expected AutoencoderThreshold."
        )

    if threshold.method != "percentile":
        raise ValueError(
            "Unsupported anomaly threshold method."
        )

    validate_percentile(
        threshold.percentile
    )

    if threshold.calibration_partition != "validation":
        raise ValueError(
            "Threshold must be calibrated on validation data."
        )

    if (
        isinstance(threshold.value, bool)
        or not isinstance(threshold.value, Real)
        or not np.isfinite(threshold.value)
        or threshold.value < 0
    ):
        raise ValueError(
            "Invalid anomaly threshold value."
        )

    if (
        isinstance(threshold.calibration_customers, bool)
        or not isinstance(
            threshold.calibration_customers,
            int,
        )
        or threshold.calibration_customers <= 0
    ):
        raise ValueError(
            "Invalid calibration customer count."
        )


def calibrate_threshold(
    validation: AutoencoderValidationResult,
    partition: str = "validation",
) -> AutoencoderThreshold:
    """Calibrate a percentile threshold using validation errors."""

    settings = load_config()["modeling"]["autoencoder"][
        "threshold"
    ]

    if settings["method"] != "percentile":
        raise ValueError(
            "Unsupported anomaly threshold method."
        )

    if settings["calibration_partition"] != "validation":
        raise ValueError(
            "Threshold calibration must use validation data."
        )

    if partition != "validation":
        raise ValueError(
            "Only validation data is allowed for calibration."
        )

    percentile = settings["percentile"]

    validate_percentile(percentile)

    errors, _ = validate_scoring_result(
        validation
    )

    value = float(
        np.percentile(
            errors,
            percentile,
            method="linear",
        )
    )

    threshold = AutoencoderThreshold(
        method="percentile",
        percentile=float(percentile),
        value=value,
        calibration_partition=partition,
        calibration_customers=len(errors),
    )

    validate_threshold(threshold)

    logger.info(
        "Anomaly threshold calibrated | "
        "percentile=%.2f | threshold=%.8f | "
        "customers=%d",
        threshold.percentile,
        threshold.value,
        threshold.calibration_customers,
    )

    return threshold


def calculate_feature_contributions(
    feature_errors: np.ndarray,
) -> np.ndarray:
    """Calculate relative squared error contributions."""

    if not isinstance(feature_errors, np.ndarray):
        raise TypeError(
            "Feature errors must be a NumPy array."
        )

    if feature_errors.dtype.kind not in "iuf":
        raise ValueError(
            "Feature errors must be numeric."
        )

    values = feature_errors.astype(
        np.float64,
        copy=True,
    )

    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] == 0
    ):
        raise ValueError(
            "Expected a non-empty feature error matrix."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite feature reconstruction errors."
        )

    if np.any(values < 0):
        raise ValueError(
            "Feature reconstruction errors cannot be negative."
        )

    # Normalize by the row maximum first to avoid
    # overflow when summing very large squared errors.
    maximums = values.max(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        values,
        maximums,
        out=np.zeros_like(values),
        where=maximums > 0,
    )

    totals = normalized.sum(
        axis=1,
        keepdims=True,
    )

    contributions = np.divide(
        normalized,
        totals,
        out=np.zeros_like(normalized),
        where=totals > 0,
    )

    return contributions


def score_customers(
    result: AutoencoderValidationResult,
    threshold: AutoencoderThreshold,
) -> AutoencoderScoringResult:
    """Score customers using an existing calibrated threshold."""

    validate_threshold(threshold)

    errors, feature_errors = validate_scoring_result(
        result
    )

    features = get_autoencoder_features()

    contributions = calculate_feature_contributions(
        feature_errors
    )

    anomaly_flags = errors > threshold.value

    dominant_indices = np.argmax(
        feature_errors,
        axis=1,
    )

    dominant_features = [
        features[index] if errors[row] > 0 else "none"
        for row, index in enumerate(dominant_indices)
    ]

    rows = np.arange(len(errors))

    dominant_contributions = contributions[
        rows,
        dominant_indices,
    ]

    scores = pd.DataFrame(
        {
            "customer_id": result.customer_ids,
            "reconstruction_error": errors,
            "anomaly_threshold": threshold.value,
            "is_anomaly": anomaly_flags,
            "dominant_feature": dominant_features,
            "dominant_feature_contribution": (
                dominant_contributions
            ),
        }
    )

    for index, feature in enumerate(features):

        scores[f"error_{feature}"] = (
            feature_errors[:, index]
        )

        scores[f"contribution_{feature}"] = (
            contributions[:, index]
        )

    # Higher reconstruction error receives a higher priority.
    # Customer ID provides deterministic ordering for ties.
    scores = scores.sort_values(
        ["reconstruction_error", "customer_id"],
        ascending=[False, True],
    ).reset_index(drop=True)

    scores.insert(
        1,
        "anomaly_rank",
        np.arange(
            1,
            len(scores) + 1,
            dtype=np.int64,
        ),
    )

    anomaly_count = int(
        anomaly_flags.sum()
    )

    customer_count = len(errors)

    summary = {
        "customer_count": customer_count,
        "anomaly_count": anomaly_count,
        "non_anomaly_count": (
            customer_count - anomaly_count
        ),
        "anomaly_rate": (
            anomaly_count / customer_count
        ),
        "threshold": threshold.value,
        **summarize_reconstruction_errors(errors),
    }

    logger.info(
        "Customer anomaly scoring completed | "
        "customers=%d | flagged=%d | rate=%.4f",
        customer_count,
        anomaly_count,
        summary["anomaly_rate"],
    )

    return AutoencoderScoringResult(
        threshold=threshold,
        scores=scores,
        summary=summary,
    )


def calibrate_and_score_validation(
    validation: AutoencoderValidationResult,
) -> AutoencoderScoringResult:
    """Calibrate and score the restored validation results."""

    threshold = calibrate_threshold(
        validation,
        partition="validation",
    )

    return score_customers(
        validation,
        threshold,
    )