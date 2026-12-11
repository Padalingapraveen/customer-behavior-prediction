
"""Generate deterministic plain-language customer churn explanations."""

import logging
from numbers import Integral

import numpy as np

from src.explainability.lime_engine import LimeCustomerExplanation
from src.explainability.shap_customers import (
    select_representative_customers,
    validate_customer_result,
    validate_threshold,
)
from src.explainability.shap_engine import ShapExplanationResult
from src.explainability.shap_local import (
    build_customer_records,
    get_customer_index,
)
from src.utils.config import load_config


logger = logging.getLogger(__name__)


FEATURE_LABELS = {
    "recency_days": "Time since last purchase",
    "frequency": "Purchase frequency",
    "monetary_total": "Total purchase spending",
    "monetary_average": "Average order spending",
    "historical_clv": "Historical customer value",
    "average_basket_size": "Average basket size",
    "purchase_frequency_trend": "Purchase frequency trend",
    "purchase_gap_variance": "Variation in purchase intervals",
    "return_rate": "Product return rate",
    "seasonal_concentration": "Seasonal purchasing concentration",
    "discount_sensitivity": "Estimated discount sensitivity",
    "engagement_score": "Customer engagement score",
}


LIMITATION = (
    "These explanations describe factors influencing the model's "
    "prediction. They do not establish the actual causes of "
    "customer churn."
)


def get_max_factors() -> int:
    """Return the configured maximum number of business factors."""

    value = load_config()[
        "explainability"
    ]["business"]["max_factors"]

    if type(value) is not int or value < 1:
        raise ValueError(
            "Business factor count must be a positive integer"
        )

    return value


def get_feature_label(feature_name: str) -> str:
    """Convert a transformed feature name into a readable label."""

    if not isinstance(feature_name, str) or not feature_name.strip():
        raise ValueError("Invalid feature name")

    if feature_name.startswith("country__country_"):
        country = feature_name.removeprefix(
            "country__country_"
        )

        if not country.strip():
            raise ValueError("Invalid country feature")

        return f"Country indicator: {country}"

    name = feature_name.removeprefix("numeric__")

    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]

    if name.startswith("affinity_"):
        category = name.removeprefix(
            "affinity_"
        ).replace("_", " ")

        if not category.strip():
            raise ValueError("Invalid affinity feature")

        return f"Product affinity: {category}"

    return name.replace("_", " ").capitalize()


def format_feature_value(
    feature_name: str,
    value: float,
) -> str:
    """Format a model feature value for business interpretation."""

    if not np.isfinite(value):
        raise ValueError("Non-finite feature value")

    name = feature_name.removeprefix("numeric__")

    if feature_name.startswith("country__country_"):

        if value not in (0.0, 1.0):
            raise ValueError("Invalid country indicator")

        return "Yes" if value == 1.0 else "No"

    if name == "recency_days":
        return f"{value:,.2f} days"

    if name == "engagement_score":
        return f"{value:,.2f} out of 100"

    if name in {
        "monetary_total",
        "monetary_average",
        "historical_clv",
    }:
        return f"{value:,.2f} GBP"

    if name in {
        "return_rate",
        "discount_sensitivity",
        "seasonal_concentration",
    } or name.startswith("affinity_"):
        return f"{value:.2%}"

    if name == "purchase_gap_variance":
        return f"{value:,.2f} days squared"

    return f"{value:,.2f}"


def describe_factor(
    feature_name: str,
    feature_value: float,
    shap_value: float,
) -> str:
    """Describe a nonzero contribution using its actual direction."""

    if not np.isfinite(shap_value):
        raise ValueError("Non-finite SHAP contribution")

    if shap_value == 0:
        raise ValueError(
            "Neutral contributions cannot be business factors"
        )

    label = get_feature_label(feature_name)

    display_value = format_feature_value(
        feature_name,
        feature_value,
    )

    direction = (
        "increases"
        if shap_value > 0
        else "reduces"
    )

    return (
        f"{label} ({display_value}) "
        f"{direction} the model's predicted churn risk."
    )


def build_business_factors(
    result: ShapExplanationResult,
    customer_id: int,
    max_factors: int,
) -> list[dict]:
    """Select and describe the strongest nonzero SHAP contributions."""

    if type(max_factors) is not int or max_factors < 1:
        raise ValueError("Invalid maximum factor count")

    index = get_customer_index(
        result,
        customer_id,
    )

    records = build_customer_records(
        result,
        index,
    )

    factors = []

    for record in records:

        contribution = float(record["shap_value"])

        if not np.isfinite(contribution):
            raise ValueError("Non-finite SHAP contribution")

        if contribution == 0:
            continue

        feature_name = record["feature_name"]
        feature_value = float(record["feature_value"])

        factors.append({
            "rank": len(factors) + 1,
            "feature_name": feature_name,
            "feature_label": get_feature_label(
                feature_name
            ),
            "feature_value": feature_value,
            "display_value": format_feature_value(
                feature_name,
                feature_value,
            ),
            "shap_value": contribution,
            "contribution_unit": "log_odds",
            "direction": record["direction"],
            "description": describe_factor(
                feature_name,
                feature_value,
                contribution,
            ),
        })

        if len(factors) == max_factors:
            break

    return factors


def build_lime_evidence(
    explanation: LimeCustomerExplanation,
    customer_id: int,
    row_index: int,
    probability: float,
    threshold: float,
    risk_type: str,
) -> dict:
    """Validate and summarize complementary LIME evidence."""

    if not isinstance(
        explanation,
        LimeCustomerExplanation,
    ):
        raise TypeError(
            "Expected LimeCustomerExplanation"
        )

    if explanation.customer_id != customer_id:
        raise ValueError("LIME customer ID mismatch")

    if explanation.row_index != row_index:
        raise ValueError("LIME customer row mismatch")

    if explanation.risk_type != risk_type:
        raise ValueError("LIME risk type mismatch")

    if not np.isclose(
        explanation.churn_probability,
        probability,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("LIME probability mismatch")

    if not np.isclose(
        explanation.threshold,
        threshold,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("LIME threshold mismatch")

    expected_class = int(probability >= threshold)

    if explanation.predicted_class != expected_class:
        raise ValueError("LIME model classification mismatch")

    metrics = [
        explanation.local_prediction,
        explanation.fidelity_r2,
        explanation.approximation_error,
    ]

    if not np.isfinite(metrics).all():
        raise ValueError("Non-finite LIME evidence")

    if explanation.fidelity_r2 > 1.0 + 1e-12:
        raise ValueError("Invalid LIME fidelity")

    expected_error = abs(
        probability - explanation.local_prediction
    )

    if not np.isclose(
        explanation.approximation_error,
        expected_error,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("LIME approximation error mismatch")

    local_class = int(
        explanation.local_prediction >= threshold
    )

    if explanation.local_predicted_class != local_class:
        raise ValueError("LIME surrogate classification mismatch")

    agreement = local_class == expected_class

    if explanation.classification_agreement != agreement:
        raise ValueError("LIME agreement mismatch")

    if agreement:
        description = (
            "The local LIME approximation agrees with "
            "the model's predicted classification."
        )
    else:
        description = (
            "The local LIME approximation disagrees with "
            "the model's predicted classification. "
            "Interpret the local approximation with caution."
        )

    within_range = (
        0.0 <= explanation.local_prediction <= 1.0
    )

    if not within_range:
        description += (
            " The local approximation is outside the "
            "valid probability range."
        )

    return {
        "method": "LIME",
        "local_prediction": float(
            explanation.local_prediction
        ),
        "fidelity_r2": float(
            explanation.fidelity_r2
        ),
        "approximation_error": float(
            explanation.approximation_error
        ),
        "classification_agreement": bool(agreement),
        "within_probability_range": bool(within_range),
        "description": description,
    }


def build_business_summary(
    probability: float,
    threshold: float,
    risk_type: str,
    factors: list[dict],
) -> str:
    """Create a readable prediction and contribution summary."""

    threshold = validate_threshold(threshold)

    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid churn probability")

    if risk_type not in {
        "low_risk",
        "high_risk",
        "borderline",
    }:
        raise ValueError("Unsupported risk type")

    predicted_class = int(
        probability >= threshold
    )

    if risk_type == "low_risk" and predicted_class != 0:
        raise ValueError("Low-risk classification mismatch")

    if risk_type == "high_risk" and predicted_class != 1:
        raise ValueError("High-risk classification mismatch")

    classification = (
        "likely to churn"
        if predicted_class == 1
        else "likely to be retained"
    )

    summary = (
        f"The model estimates a {probability:.2%} "
        f"probability of customer churn within 90 days. "
        f"Using the {threshold:.2%} classification threshold, "
        f"the customer is classified as {classification}."
    )

    if risk_type == "borderline":
        summary += (
            " This customer is the selected borderline example, "
            "with a prediction closest to the classification "
            "threshold among the remaining representative "
            "customer candidates."
        )

    if factors:
        summary += " The strongest contributing factors are: "

        summary += " ".join(
            factor["description"]
            for factor in factors
        )
    else:
        summary += (
            " No nonzero individual SHAP contributions "
            "were identified."
        )

    return summary


def build_customer_business_explanation(
    result: ShapExplanationResult,
    customer_id: int,
    risk_type: str,
    threshold: float,
    lime_explanation: LimeCustomerExplanation,
    max_factors: int | None = None,
) -> dict:
    """Generate a validated business explanation for one customer."""

    validate_customer_result(result)

    threshold = validate_threshold(threshold)

    if (
        isinstance(customer_id, bool)
        or not isinstance(customer_id, Integral)
    ):
        raise ValueError("Invalid customer ID")

    index = get_customer_index(
        result,
        customer_id,
    )

    probability = float(
        result.probabilities[index]
    )

    if max_factors is None:
        max_factors = get_max_factors()

    factors = build_business_factors(
        result=result,
        customer_id=customer_id,
        max_factors=max_factors,
    )

    summary = build_business_summary(
        probability=probability,
        threshold=threshold,
        risk_type=risk_type,
        factors=factors,
    )

    lime_evidence = build_lime_evidence(
        explanation=lime_explanation,
        customer_id=int(customer_id),
        row_index=index,
        probability=probability,
        threshold=threshold,
        risk_type=risk_type,
    )

    record = {
        "customer_id": int(customer_id),
        "risk_type": risk_type,
        "churn_probability": probability,
        "predicted_class": int(
            probability >= threshold
        ),
        "classification_threshold": threshold,
        "prediction_horizon_days": 90,
        "primary_explanation_method": "SHAP",
        "factor_count": len(factors),
        "factors": factors,
        "business_summary": summary,
        "complementary_evidence": lime_evidence,
        "limitation": LIMITATION,
    }

    logger.info(
        "Generated business explanation: "
        "customer=%d factors=%d",
        customer_id,
        len(factors),
    )

    return record


def build_business_explanations(
    result: ShapExplanationResult,
    threshold: float,
    lime_explanations: tuple[LimeCustomerExplanation, ...],
) -> dict:
    """Generate business explanations for representative customers."""

    validate_customer_result(result)

    threshold = validate_threshold(threshold)

    max_factors = get_max_factors()

    representatives = select_representative_customers(
        result,
        threshold,
    )

    if len(lime_explanations) != len(representatives):
        raise ValueError(
            "Representative LIME explanation count mismatch"
        )

    lime_by_customer = {}

    for explanation in lime_explanations:

        if not isinstance(
            explanation,
            LimeCustomerExplanation,
        ):
            raise TypeError(
                "Expected LimeCustomerExplanation"
            )

        if explanation.customer_id in lime_by_customer:
            raise ValueError("Duplicate LIME customer")

        lime_by_customer[
            explanation.customer_id
        ] = explanation

    expected_ids = set(
        representatives["customer_id"]
    )

    if set(lime_by_customer) != expected_ids:
        raise ValueError(
            "Representative customer coverage mismatch"
        )

    records = []

    for row in representatives.itertuples(index=False):

        customer_id = int(row.customer_id)

        records.append(
            build_customer_business_explanation(
                result=result,
                customer_id=customer_id,
                risk_type=row.risk_type,
                threshold=threshold,
                lime_explanation=lime_by_customer[
                    customer_id
                ],
                max_factors=max_factors,
            )
        )

    logger.info(
        "Generated %d business explanations",
        len(records),
    )

    return {
        "schema_version": "1.0.0",
        "evaluation_partition": "validation",
        "generation_method": "deterministic_templates",
        "customer_count": len(records),
        "max_factors": max_factors,
        "customers": records,
    }
