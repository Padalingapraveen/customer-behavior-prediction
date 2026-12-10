"""Deterministic representative customer selection for SHAP."""

import logging
from numbers import Integral, Real

import numpy as np
import pandas as pd

from scipy.special import expit

from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.explainability.shap_global import (
    validate_global_result,
)
from src.utils.config import load_config


logger = logging.getLogger(__name__)


def validate_threshold(threshold: float) -> float:
    """Validate a binary classification threshold."""

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError(
            "Threshold must be between zero and one"
        )

    return float(threshold)


def validate_vector(
    values: np.ndarray,
    count: int,
    name: str,
) -> np.ndarray:
    """Validate an aligned numerical customer vector."""

    if not isinstance(values, np.ndarray):
        raise ValueError(
            f"{name} must be a NumPy array"
        )

    if values.shape != (count,):
        raise ValueError(
            f"{name} shape mismatch"
        )

    if values.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must be numeric"
        )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} contains non-finite values"
        )

    return values.astype(
        np.float64,
        copy=False,
    )


def validate_customer_result(
    result: ShapExplanationResult,
) -> None:
    """Validate customer-level explanation consistency."""

    validate_global_result(result)

    count = len(result.customer_ids)

    if count < 3:
        raise ValueError(
            "At least three customers are required"
        )

    for customer_id in result.customer_ids:

        if (
            isinstance(customer_id, bool)
            or not isinstance(customer_id, Integral)
            or not 0 < customer_id < 2**63
        ):
            raise ValueError(
                "Invalid customer ID"
            )

    probabilities = validate_vector(
        result.probabilities,
        count,
        "Probabilities",
    )

    raw_scores = validate_vector(
        result.raw_scores,
        count,
        "Raw scores",
    )

    base_values = validate_vector(
        result.base_values,
        count,
        "Base values",
    )

    reconstructed_raw = validate_vector(
        result.reconstructed_raw_scores,
        count,
        "Reconstructed raw scores",
    )

    reconstructed_probabilities = validate_vector(
        result.reconstructed_probabilities,
        count,
        "Reconstructed probabilities",
    )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            "Probabilities outside valid range"
        )

    settings = load_config()[
        "explainability"
    ]["shap"]

    atol = settings["additivity_atol"]
    rtol = settings["additivity_rtol"]

    calculated_raw = (
        base_values
        + result.values.sum(axis=1)
    )

    comparisons = (
        (
            calculated_raw,
            raw_scores,
            "SHAP additivity mismatch",
        ),
        (
            reconstructed_raw,
            raw_scores,
            "Raw score reconstruction mismatch",
        ),
        (
            expit(raw_scores),
            probabilities,
            "Probability reconstruction mismatch",
        ),
        (
            reconstructed_probabilities,
            probabilities,
            "Stored probability reconstruction mismatch",
        ),
    )

    for actual, expected, message in comparisons:

        if not np.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        ):
            raise ValueError(message)


def select_customer_indices(
    probabilities: np.ndarray,
    customer_ids: tuple[int, ...],
    threshold: float,
) -> dict[str, int]:
    """Select three distinct representative customer rows."""

    threshold = validate_threshold(threshold)

    count = len(customer_ids)

    if count < 3:
        raise ValueError(
            "At least three customers are required"
        )

    if len(set(customer_ids)) != count:
        raise ValueError(
            "Duplicate customer IDs"
        )

    for customer_id in customer_ids:

        if (
            isinstance(customer_id, bool)
            or not isinstance(customer_id, Integral)
            or not 0 < customer_id < 2**63
        ):
            raise ValueError(
                "Invalid customer ID"
            )

    probabilities = validate_vector(
        probabilities,
        count,
        "Probabilities",
    )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            "Probabilities outside valid range"
        )

    low_candidates = [
        index
        for index in range(count)
        if probabilities[index] < threshold
    ]

    high_candidates = [
        index
        for index in range(count)
        if probabilities[index] >= threshold
    ]

    if not low_candidates or not high_candidates:
        raise ValueError(
            "Both predicted classes are required"
        )

    low_index = min(
        low_candidates,
        key=lambda index: (
            probabilities[index],
            customer_ids[index],
        ),
    )

    high_index = min(
        high_candidates,
        key=lambda index: (
            -probabilities[index],
            customer_ids[index],
        ),
    )

    remaining = [
        index
        for index in range(count)
        if index not in (
            low_index,
            high_index,
        )
    ]

    borderline_index = min(
        remaining,
        key=lambda index: (
            abs(
                probabilities[index]
                - threshold
            ),
            customer_ids[index],
        ),
    )

    return {
        "low_risk": low_index,
        "high_risk": high_index,
        "borderline": borderline_index,
    }


def select_representative_customers(
    result: ShapExplanationResult,
    threshold: float,
) -> pd.DataFrame:
    """Build the representative customer explanation table."""

    validate_customer_result(result)

    threshold = validate_threshold(threshold)

    selected = select_customer_indices(
        result.probabilities,
        result.customer_ids,
        threshold,
    )

    records = []

    for risk_type, index in selected.items():

        probability = float(
            result.probabilities[index]
        )

        base_value = float(
            result.base_values[index]
        )

        raw_score = float(
            result.raw_scores[index]
        )

        contributions = result.values[index]

        dominant_index = int(
            np.argmax(
                np.abs(contributions)
            )
        )

        dominant_value = float(
            contributions[dominant_index]
        )

        dominant_feature = (
            result.feature_names[dominant_index]
            if dominant_value != 0
            else "none"
        )

        reconstructed_probability = float(
            result.reconstructed_probabilities[index]
        )

        records.append({
            "risk_type": risk_type,
            "customer_id": int(
                result.customer_ids[index]
            ),
            "row_index": index,
            "churn_probability": probability,
            "predicted_class": int(
                probability >= threshold
            ),
            "threshold": threshold,
            "distance_to_threshold": abs(
                probability - threshold
            ),
            "base_value": base_value,
            "baseline_probability": float(
                expit(base_value)
            ),
            "raw_score": raw_score,
            "shap_sum": float(
                contributions.sum()
            ),
            "reconstructed_probability": (
                reconstructed_probability
            ),
            "probability_difference": abs(
                probability
                - reconstructed_probability
            ),
            "dominant_feature": dominant_feature,
            "dominant_shap_value": dominant_value,
        })

    customers = pd.DataFrame(records)

    integer_columns = [
        "customer_id",
        "row_index",
        "predicted_class",
    ]

    customers[integer_columns] = (
        customers[integer_columns].astype(
            np.int64
        )
    )

    if not customers["customer_id"].is_unique:
        raise RuntimeError(
            "Representative customers must be distinct"
        )

    logger.info(
        "Selected representative customers: %s",
        customers[
            ["risk_type", "customer_id"]
        ].to_dict(orient="records"),
    )

    return customers