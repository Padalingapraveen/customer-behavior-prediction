"""Calculate and verify LightGBM SHAP explanations."""

import logging

from dataclasses import dataclass
from numbers import Real

import numpy as np
import shap

from scipy.special import expit

from src.explainability.shap_dataset import ShapPreparedData
from src.utils.config import load_config


logger = logging.getLogger(__name__)


@dataclass
class ShapExplanationResult:
    """Store verified customer-level SHAP explanations."""

    customer_ids: tuple[int, ...]
    feature_names: tuple[str, ...]
    values: np.ndarray
    base_values: np.ndarray
    feature_values: np.ndarray
    raw_scores: np.ndarray
    probabilities: np.ndarray
    reconstructed_raw_scores: np.ndarray
    reconstructed_probabilities: np.ndarray
    max_additivity_error: float
    max_probability_error: float


def validate_tolerance(value: float) -> float:
    """Validate a finite positive numerical tolerance."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            "Tolerance must be finite and positive"
        )

    return float(value)


def normalize_shap_values(
    values: object,
    customer_count: int,
    feature_count: int,
    positive_class: int = 1,
) -> np.ndarray:
    """Normalize binary-classification SHAP output."""

    if positive_class != 1:
        raise ValueError(
            "Positive class must represent churn"
        )

    if customer_count <= 0 or feature_count <= 0:
        raise ValueError(
            "Customer and feature counts must be positive"
        )

    expected_shape = (
        customer_count,
        feature_count,
    )

    if isinstance(values, list):

        if len(values) != 2:
            raise ValueError(
                "Expected two binary-class SHAP arrays"
            )

        values = values[positive_class]

    array = np.asarray(values)

    if array.dtype.kind not in "iuf":
        raise ValueError(
            "SHAP values must be numeric"
        )

    if array.ndim == 3:

        if array.shape != (
            customer_count,
            feature_count,
            2,
        ):
            raise ValueError(
                "Unexpected multiclass SHAP shape"
            )

        array = array[:, :, positive_class]

    if array.shape != expected_shape:
        raise ValueError(
            f"Expected SHAP shape {expected_shape}, "
            f"received {array.shape}"
        )

    array = array.astype(
        np.float64,
        copy=True,
    )

    if not np.isfinite(array).all():
        raise ValueError(
            "SHAP values contain non-finite numbers"
        )

    return array


def normalize_base_values(
    expected_value: object,
    customer_count: int,
    positive_class: int = 1,
) -> np.ndarray:
    """Expand the positive-class baseline to every customer."""

    if positive_class != 1:
        raise ValueError(
            "Positive class must represent churn"
        )

    if customer_count <= 0:
        raise ValueError(
            "Customer count must be positive"
        )

    array = np.asarray(expected_value)

    if array.dtype.kind not in "iuf":
        raise ValueError(
            "Base value must be numeric"
        )

    if array.ndim == 0:

        baseline = float(array)

    elif array.shape == (1,):

        baseline = float(array[0])

    elif array.shape == (2,):

        baseline = float(
            array[positive_class]
        )

    else:

        raise ValueError(
            "Unexpected SHAP baseline shape"
        )

    if not np.isfinite(baseline):
        raise ValueError(
            "SHAP baseline must be finite"
        )

    return np.full(
        customer_count,
        baseline,
        dtype=np.float64,
    )


def verify_shap_additivity(
    values: np.ndarray,
    base_values: np.ndarray,
    raw_scores: np.ndarray,
    probabilities: np.ndarray,
    atol: float,
    rtol: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Verify raw-score and probability reconstruction."""

    atol = validate_tolerance(atol)
    rtol = validate_tolerance(rtol)

    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] == 0
    ):
        raise ValueError(
            "SHAP values must be a nonempty matrix"
        )

    customer_count = values.shape[0]

    arrays = (
        values,
        base_values,
        raw_scores,
        probabilities,
    )

    for array in arrays:

        if (
            not isinstance(array, np.ndarray)
            or array.dtype.kind not in "iuf"
            or not np.isfinite(array).all()
        ):
            raise ValueError(
                "Invalid numerical explanation array"
            )

    for array in (
        base_values,
        raw_scores,
        probabilities,
    ):

        if array.shape != (customer_count,):
            raise ValueError(
                "Explanation row alignment mismatch"
            )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            "Probability outside valid range"
        )

    reconstructed_raw = (
        base_values
        + values.sum(axis=1, dtype=np.float64)
    )

    if not np.isfinite(reconstructed_raw).all():
        raise ValueError(
            "Non-finite reconstructed raw scores"
        )

    reconstructed_probabilities = expit(
        reconstructed_raw
    )

    raw_error = float(
        np.max(
            np.abs(
                reconstructed_raw - raw_scores
            )
        )
    )

    probability_error = float(
        np.max(
            np.abs(
                reconstructed_probabilities
                - probabilities
            )
        )
    )

    if not np.allclose(
        reconstructed_raw,
        raw_scores,
        atol=atol,
        rtol=rtol,
    ):
        raise ValueError(
            "SHAP raw-score additivity failed. "
            f"Maximum error: {raw_error}"
        )

    if not np.allclose(
        reconstructed_probabilities,
        probabilities,
        atol=atol,
        rtol=rtol,
    ):
        raise ValueError(
            "SHAP probability reconstruction failed. "
            f"Maximum error: {probability_error}"
        )

    return (
        reconstructed_raw,
        reconstructed_probabilities,
        raw_error,
        probability_error,
    )


def calculate_shap_explanations(
    data: ShapPreparedData,
) -> ShapExplanationResult:
    """Explain the fitted LightGBM model without retraining."""

    if not isinstance(data, ShapPreparedData):
        raise TypeError(
            "Expected ShapPreparedData"
        )

    settings = load_config()[
        "explainability"
    ]["shap"]

    if settings["evaluation_partition"] != "validation":
        raise ValueError(
            "Only validation explanations are supported"
        )

    if settings["model_output"] != "raw":
        raise ValueError(
            "SHAP model output must be raw"
        )

    if (
        settings["feature_perturbation"]
        != "tree_path_dependent"
    ):
        raise ValueError(
            "Unexpected SHAP perturbation method"
        )

    positive_class = settings["positive_class"]

    if positive_class != 1:
        raise ValueError(
            "Positive class must represent churn"
        )

    customer_count = len(data.customer_ids)
    feature_count = len(data.feature_names)

    if customer_count == 0 or feature_count == 0:
        raise ValueError(
            "Explanation data cannot be empty"
        )

    if len(set(data.customer_ids)) != customer_count:
        raise ValueError(
            "Duplicate explanation customer IDs"
        )

    if len(set(data.feature_names)) != feature_count:
        raise ValueError(
            "Duplicate explanation feature names"
        )

    if (
        tuple(data.transformed_features.columns)
        != data.feature_names
    ):
        raise ValueError(
            "Explanation feature ordering mismatch"
        )

    feature_values = (
        data.transformed_features.to_numpy(
            dtype=np.float64,
            copy=True,
        )
    )

    if feature_values.shape != (
        customer_count,
        feature_count,
    ):
        raise ValueError(
            "Explanation feature shape mismatch"
        )

    if not np.isfinite(feature_values).all():
        raise ValueError(
            "Explanation features contain non-finite values"
        )

    logger.info(
        "Calculating SHAP explanations: "
        "%d customers, %d features",
        customer_count,
        feature_count,
    )

    explainer = shap.TreeExplainer(
        model=data.classifier,
        model_output=settings["model_output"],
        feature_perturbation=settings[
            "feature_perturbation"
        ],
    )

    raw_values = explainer.shap_values(
        data.transformed_features,
        check_additivity=True,
    )

    values = normalize_shap_values(
        raw_values,
        customer_count=customer_count,
        feature_count=feature_count,
        positive_class=positive_class,
    )

    base_values = normalize_base_values(
        explainer.expected_value,
        customer_count=customer_count,
        positive_class=positive_class,
    )

    (
        reconstructed_raw,
        reconstructed_probabilities,
        raw_error,
        probability_error,
    ) = verify_shap_additivity(
        values=values,
        base_values=base_values,
        raw_scores=data.raw_scores,
        probabilities=data.probabilities,
        atol=settings["additivity_atol"],
        rtol=settings["additivity_rtol"],
    )

    logger.info(
        "SHAP verification completed: "
        "raw_error=%.12g, probability_error=%.12g",
        raw_error,
        probability_error,
    )

    return ShapExplanationResult(
        customer_ids=data.customer_ids,
        feature_names=data.feature_names,
        values=values,
        base_values=base_values,
        feature_values=feature_values,
        raw_scores=data.raw_scores.copy(),
        probabilities=data.probabilities.copy(),
        reconstructed_raw_scores=reconstructed_raw,
        reconstructed_probabilities=(
            reconstructed_probabilities
        ),
        max_additivity_error=raw_error,
        max_probability_error=probability_error,
    )