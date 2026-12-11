
"""Unit tests for deterministic business churn explanations."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import logit

from src.explainability import business_explanations as business
from src.explainability.lime_engine import LimeCustomerExplanation
from src.explainability.shap_engine import ShapExplanationResult


@pytest.fixture
def shap_result() -> ShapExplanationResult:
    """Create consistent synthetic SHAP explanations."""

    probabilities = np.array(
        [0.10, 0.90, 0.49],
        dtype=np.float64,
    )

    values = np.array([
        [-0.4, -0.8, -0.2, 0.0],
        [0.7, 0.9, 0.3, 0.0],
        [-0.6, 0.25, -0.1, 0.0],
    ])

    feature_values = np.array([
        [7.0, 98.0, 80.0, 1.0],
        [578.0, 7.0, 1.0, 1.0],
        [39.0, 41.0, 5.0, 1.0],
    ])

    raw_scores = logit(probabilities)

    base_values = raw_scores - values.sum(axis=1)

    return ShapExplanationResult(
        customer_ids=(101, 102, 103),
        feature_names=(
            "numeric__recency_days",
            "numeric__engagement_score",
            "numeric__frequency",
            "country__country_United Kingdom",
        ),
        values=values,
        base_values=base_values,
        feature_values=feature_values,
        raw_scores=raw_scores,
        probabilities=probabilities,
        reconstructed_raw_scores=raw_scores.copy(),
        reconstructed_probabilities=probabilities.copy(),
        max_additivity_error=0.0,
        max_probability_error=0.0,
    )


def make_lime(
    customer_id: int,
    row_index: int,
    risk_type: str,
    probability: float,
    local_prediction: float,
) -> LimeCustomerExplanation:
    """Create internally consistent synthetic LIME evidence."""

    threshold = 0.5

    predicted_class = int(probability >= threshold)

    local_class = int(local_prediction >= threshold)

    return LimeCustomerExplanation(
        customer_id=customer_id,
        risk_type=risk_type,
        row_index=row_index,
        churn_probability=probability,
        predicted_class=predicted_class,
        threshold=threshold,
        local_prediction=local_prediction,
        local_predicted_class=local_class,
        classification_agreement=(
            predicted_class == local_class
        ),
        intercept=local_prediction,
        fidelity_r2=0.6,
        approximation_error=abs(
            probability - local_prediction
        ),
        reconstruction_error=0.0,
        num_samples=5000,
        contributions=(),
    )


@pytest.fixture
def lime_results() -> tuple[LimeCustomerExplanation, ...]:
    """Create complementary evidence for three customers."""

    return (
        make_lime(101, 0, "low_risk", 0.10, 0.15),
        make_lime(102, 1, "high_risk", 0.90, 0.85),
        make_lime(103, 2, "borderline", 0.49, 0.55),
    )


def test_configured_max_factors() -> None:
    """Verify the configured factor count."""

    assert business.get_max_factors() == 3


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 2.5, "3", None],
)
def test_invalid_max_factors(
    monkeypatch: pytest.MonkeyPatch,
    value: object,
) -> None:
    """Reject invalid factor configuration."""

    monkeypatch.setattr(
        business,
        "load_config",
        lambda: {
            "explainability": {
                "business": {
                    "max_factors": value,
                }
            }
        },
    )

    with pytest.raises(ValueError):
        business.get_max_factors()


@pytest.mark.parametrize(
    "name,expected",
    [
        (
            "numeric__recency_days",
            "Time since last purchase",
        ),
        (
            "numeric__frequency",
            "Purchase frequency",
        ),
        (
            "numeric__monetary_total",
            "Total purchase spending",
        ),
        (
            "numeric__monetary_average",
            "Average order spending",
        ),
        (
            "numeric__historical_clv",
            "Historical customer value",
        ),
        (
            "numeric__average_basket_size",
            "Average basket size",
        ),
        (
            "numeric__purchase_frequency_trend",
            "Purchase frequency trend",
        ),
        (
            "numeric__purchase_gap_variance",
            "Variation in purchase intervals",
        ),
        (
            "numeric__return_rate",
            "Product return rate",
        ),
        (
            "numeric__seasonal_concentration",
            "Seasonal purchasing concentration",
        ),
        (
            "numeric__discount_sensitivity",
            "Estimated discount sensitivity",
        ),
        (
            "numeric__engagement_score",
            "Customer engagement score",
        ),
        (
            "numeric__affinity_home_decor",
            "Product affinity: home decor",
        ),
        (
            "country__country_United Kingdom",
            "Country indicator: United Kingdom",
        ),
        (
            "numeric__custom_feature",
            "Custom feature",
        ),
    ],
)
def test_feature_labels(
    name: str,
    expected: str,
) -> None:
    """Verify readable feature labels."""

    assert business.get_feature_label(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        None,
        123,
        "country__country_",
        "numeric__affinity_",
    ],
)
def test_invalid_feature_labels(
    name: object,
) -> None:
    """Reject malformed feature names."""

    with pytest.raises(ValueError):
        business.get_feature_label(name)


@pytest.mark.parametrize(
    "name,value,expected",
    [
        (
            "numeric__recency_days",
            578.0,
            "578.00 days",
        ),
        (
            "numeric__engagement_score",
            98.57,
            "98.57 out of 100",
        ),
        (
            "numeric__monetary_total",
            1500.0,
            "1,500.00 GBP",
        ),
        (
            "numeric__monetary_average",
            25.5,
            "25.50 GBP",
        ),
        (
            "numeric__historical_clv",
            -100.0,
            "-100.00 GBP",
        ),
        (
            "numeric__return_rate",
            2.5,
            "250.00%",
        ),
        (
            "numeric__discount_sensitivity",
            0.2,
            "20.00%",
        ),
        (
            "numeric__seasonal_concentration",
            0.5,
            "50.00%",
        ),
        (
            "numeric__affinity_home_decor",
            0.75,
            "75.00%",
        ),
        (
            "numeric__purchase_gap_variance",
            25.0,
            "25.00 days squared",
        ),
        (
            "numeric__purchase_frequency_trend",
            -1.0,
            "-1.00",
        ),
        (
            "numeric__frequency",
            10.0,
            "10.00",
        ),
        (
            "country__country_United Kingdom",
            1.0,
            "Yes",
        ),
        (
            "country__country_United Kingdom",
            0.0,
            "No",
        ),
    ],
)
def test_feature_value_formatting(
    name: str,
    value: float,
    expected: str,
) -> None:
    """Verify domain-aware feature formatting."""

    assert business.format_feature_value(
        name,
        value,
    ) == expected


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_feature_values(
    value: float,
) -> None:
    """Reject nonfinite numerical feature values."""

    with pytest.raises(ValueError):
        business.format_feature_value(
            "numeric__frequency",
            value,
        )


@pytest.mark.parametrize(
    "value",
    [-1.0, 0.5, 2.0],
)
def test_invalid_country_indicator(
    value: float,
) -> None:
    """Reject invalid one-hot indicator values."""

    with pytest.raises(ValueError):
        business.format_feature_value(
            "country__country_United Kingdom",
            value,
        )


@pytest.mark.parametrize(
    "contribution,direction",
    [
        (0.5, "increases"),
        (-0.5, "reduces"),
    ],
)
def test_factor_direction(
    contribution: float,
    direction: str,
) -> None:
    """Use actual SHAP direction in business language."""

    description = business.describe_factor(
        "numeric__engagement_score",
        50.0,
        contribution,
    )

    assert direction in description
    assert "model's predicted churn risk" in description


@pytest.mark.parametrize(
    "contribution",
    [0.0, np.nan, np.inf, -np.inf],
)
def test_invalid_factor_contribution(
    contribution: float,
) -> None:
    """Reject neutral and nonfinite business factors."""

    with pytest.raises(ValueError):
        business.describe_factor(
            "numeric__frequency",
            5.0,
            contribution,
        )


def test_business_factor_ranking(
    shap_result: ShapExplanationResult,
) -> None:
    """Rank factors by absolute SHAP magnitude."""

    factors = business.build_business_factors(
        shap_result,
        customer_id=101,
        max_factors=3,
    )

    assert len(factors) == 3

    assert [
        factor["rank"]
        for factor in factors
    ] == [1, 2, 3]

    assert [
        factor["feature_name"]
        for factor in factors
    ] == [
        "numeric__engagement_score",
        "numeric__recency_days",
        "numeric__frequency",
    ]

    assert all(
        factor["direction"] == "decreases_risk"
        for factor in factors
    )

    assert all(
        factor["contribution_unit"] == "log_odds"
        for factor in factors
    )


def test_business_factor_limit(
    shap_result: ShapExplanationResult,
) -> None:
    """Respect the configured maximum factor count."""

    factors = business.build_business_factors(
        shap_result,
        customer_id=102,
        max_factors=2,
    )

    assert len(factors) == 2


def test_zero_contribution_exclusion(
    shap_result: ShapExplanationResult,
) -> None:
    """Exclude neutral features even with a larger limit."""

    factors = business.build_business_factors(
        shap_result,
        customer_id=101,
        max_factors=10,
    )

    assert len(factors) == 3

    assert all(
        factor["shap_value"] != 0
        for factor in factors
    )


def test_all_zero_contributions(
    shap_result: ShapExplanationResult,
) -> None:
    """Allow an empty factor list for a neutral explanation."""

    values = shap_result.values.copy()

    values[0] = 0.0

    base_values = (
        shap_result.raw_scores
        - values.sum(axis=1)
    )

    result = replace(
        shap_result,
        values=values,
        base_values=base_values,
    )

    factors = business.build_business_factors(
        result,
        customer_id=101,
        max_factors=3,
    )

    assert factors == []


def test_nonfinite_business_factor(
    shap_result: ShapExplanationResult,
) -> None:
    """Reject nonfinite selected contributions."""

    values = shap_result.values.copy()

    values[0, 0] = np.inf

    result = replace(
        shap_result,
        values=values,
    )

    with pytest.raises(ValueError):
        business.build_business_factors(
            result,
            customer_id=101,
            max_factors=3,
        )


@pytest.mark.parametrize(
    "max_factors",
    [0, -1, True, 1.5],
)
def test_invalid_factor_limit(
    shap_result: ShapExplanationResult,
    max_factors: object,
) -> None:
    """Reject invalid direct factor limits."""

    with pytest.raises(ValueError):
        business.build_business_factors(
            shap_result,
            customer_id=101,
            max_factors=max_factors,
        )


def test_unknown_factor_customer(
    shap_result: ShapExplanationResult,
) -> None:
    """Reject unknown customer identifiers."""

    with pytest.raises(ValueError):
        business.build_business_factors(
            shap_result,
            customer_id=999,
            max_factors=3,
        )


def test_lime_agreement(
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Preserve agreement and fidelity information."""

    evidence = business.build_lime_evidence(
        explanation=lime_results[0],
        customer_id=101,
        row_index=0,
        probability=0.10,
        threshold=0.5,
        risk_type="low_risk",
    )

    assert evidence["method"] == "LIME"

    assert evidence["classification_agreement"] is True

    assert evidence["within_probability_range"] is True

    assert evidence["fidelity_r2"] == pytest.approx(0.6)

    assert evidence["approximation_error"] == pytest.approx(
        0.05
    )

    assert "agrees" in evidence["description"]


def test_lime_disagreement(
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Expose disagreement without changing the model decision."""

    evidence = business.build_lime_evidence(
        explanation=lime_results[2],
        customer_id=103,
        row_index=2,
        probability=0.49,
        threshold=0.5,
        risk_type="borderline",
    )

    assert evidence["classification_agreement"] is False

    assert "disagrees" in evidence["description"]

    assert "caution" in evidence["description"]


def test_lime_outside_probability_range() -> None:
    """Preserve and disclose an out-of-range surrogate output."""

    explanation = make_lime(
        101,
        0,
        "low_risk",
        0.10,
        -0.05,
    )

    evidence = business.build_lime_evidence(
        explanation=explanation,
        customer_id=101,
        row_index=0,
        probability=0.10,
        threshold=0.5,
        risk_type="low_risk",
    )

    assert evidence["local_prediction"] == -0.05

    assert evidence["within_probability_range"] is False

    assert "outside" in evidence["description"]


def test_negative_lime_fidelity(
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Preserve valid negative surrogate R-squared values."""

    explanation = replace(
        lime_results[0],
        fidelity_r2=-0.2,
    )

    evidence = business.build_lime_evidence(
        explanation=explanation,
        customer_id=101,
        row_index=0,
        probability=0.10,
        threshold=0.5,
        risk_type="low_risk",
    )

    assert evidence["fidelity_r2"] == -0.2


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", 999),
        ("row_index", 2),
        ("risk_type", "high_risk"),
        ("churn_probability", 0.25),
        ("threshold", 0.6),
        ("predicted_class", 1),
        ("local_prediction", np.nan),
        ("fidelity_r2", np.inf),
        ("fidelity_r2", 1.5),
        ("approximation_error", np.nan),
        ("approximation_error", -0.1),
        ("approximation_error", 0.25),
        ("local_predicted_class", 1),
        ("classification_agreement", False),
    ],
)
def test_invalid_lime_evidence(
    lime_results: tuple[LimeCustomerExplanation, ...],
    field: str,
    value: object,
) -> None:
    """Reject inconsistent complementary evidence."""

    explanation = replace(
        lime_results[0],
        **{field: value},
    )

    with pytest.raises(ValueError):
        business.build_lime_evidence(
            explanation=explanation,
            customer_id=101,
            row_index=0,
            probability=0.10,
            threshold=0.5,
            risk_type="low_risk",
        )


def test_invalid_lime_evidence_type() -> None:
    """Reject an unsupported evidence object."""

    with pytest.raises(TypeError):
        business.build_lime_evidence(
            explanation=None,
            customer_id=101,
            row_index=0,
            probability=0.10,
            threshold=0.5,
            risk_type="low_risk",
        )


@pytest.mark.parametrize(
    "probability,risk_type,expected",
    [
        (0.10, "low_risk", "likely to be retained"),
        (0.90, "high_risk", "likely to churn"),
        (0.49, "borderline", "likely to be retained"),
        (0.51, "borderline", "likely to churn"),
        (0.50, "borderline", "likely to churn"),
        (0.00, "low_risk", "likely to be retained"),
        (1.00, "high_risk", "likely to churn"),
    ],
)
def test_business_summary(
    probability: float,
    risk_type: str,
    expected: str,
) -> None:
    """Preserve classification and prediction horizon."""

    summary = business.build_business_summary(
        probability=probability,
        threshold=0.5,
        risk_type=risk_type,
        factors=[
            {
                "description": "Example contribution.",
            }
        ],
    )

    assert f"{probability:.2%}" in summary

    assert "50.00%" in summary

    assert "90 days" in summary

    assert expected in summary

    assert "Example contribution." in summary

    if risk_type == "borderline":
        assert "borderline" in summary


def test_summary_without_factors() -> None:
    """Explain the absence of nonzero contributions."""

    summary = business.build_business_summary(
        probability=0.1,
        threshold=0.5,
        risk_type="low_risk",
        factors=[],
    )

    assert "No nonzero" in summary


@pytest.mark.parametrize(
    "probability,threshold,risk_type",
    [
        (-0.1, 0.5, "low_risk"),
        (1.1, 0.5, "high_risk"),
        (np.nan, 0.5, "borderline"),
        (np.inf, 0.5, "high_risk"),
        (0.1, 0.0, "low_risk"),
        (0.9, 1.0, "high_risk"),
        (0.1, 0.5, "unknown"),
        (0.9, 0.5, "low_risk"),
        (0.1, 0.5, "high_risk"),
    ],
)
def test_invalid_business_summary(
    probability: float,
    threshold: float,
    risk_type: str,
) -> None:
    """Reject invalid probabilities and classifications."""

    with pytest.raises(ValueError):
        business.build_business_summary(
            probability=probability,
            threshold=threshold,
            risk_type=risk_type,
            factors=[],
        )


def test_customer_business_explanation(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Generate a complete validated customer explanation."""

    record = business.build_customer_business_explanation(
        result=shap_result,
        customer_id=102,
        risk_type="high_risk",
        threshold=0.5,
        lime_explanation=lime_results[1],
    )

    assert record["customer_id"] == 102

    assert record["churn_probability"] == 0.90

    assert record["predicted_class"] == 1

    assert record["classification_threshold"] == 0.5

    assert record["prediction_horizon_days"] == 90

    assert record["primary_explanation_method"] == "SHAP"

    assert record["factor_count"] == 3

    assert record["factors"][0]["feature_name"] == (
        "numeric__engagement_score"
    )

    assert "90.00%" in record["business_summary"]

    assert "do not establish" in record["limitation"]

    assert record["complementary_evidence"][
        "classification_agreement"
    ] is True


def test_customer_custom_factor_limit(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Support an explicit factor limit."""

    record = business.build_customer_business_explanation(
        result=shap_result,
        customer_id=101,
        risk_type="low_risk",
        threshold=0.5,
        lime_explanation=lime_results[0],
        max_factors=1,
    )

    assert record["factor_count"] == 1


def test_borderline_model_classification_preserved(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Do not replace the model class with the LIME class."""

    record = business.build_customer_business_explanation(
        result=shap_result,
        customer_id=103,
        risk_type="borderline",
        threshold=0.5,
        lime_explanation=lime_results[2],
    )

    assert record["predicted_class"] == 0

    assert record["churn_probability"] == 0.49

    assert record["complementary_evidence"][
        "classification_agreement"
    ] is False


@pytest.mark.parametrize(
    "customer_id",
    [True, 101.5, "101", 999],
)
def test_invalid_business_customer(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
    customer_id: object,
) -> None:
    """Reject invalid customer identifiers."""

    with pytest.raises(ValueError):
        business.build_customer_business_explanation(
            result=shap_result,
            customer_id=customer_id,
            risk_type="low_risk",
            threshold=0.5,
            lime_explanation=lime_results[0],
        )


def test_complete_business_explanations(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Generate all representative customer explanations."""

    output = business.build_business_explanations(
        result=shap_result,
        threshold=0.5,
        lime_explanations=lime_results,
    )

    assert output["schema_version"] == "1.0.0"

    assert output["evaluation_partition"] == "validation"

    assert output["generation_method"] == (
        "deterministic_templates"
    )

    assert output["customer_count"] == 3

    assert output["max_factors"] == 3

    assert [
        record["customer_id"]
        for record in output["customers"]
    ] == [101, 102, 103]

    assert [
        record["risk_type"]
        for record in output["customers"]
    ] == [
        "low_risk",
        "high_risk",
        "borderline",
    ]


def test_business_json_serialization(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Verify strict JSON compatibility and round-trip equality."""

    output = business.build_business_explanations(
        shap_result,
        0.5,
        lime_results,
    )

    serialized = json.dumps(
        output,
        allow_nan=False,
        sort_keys=True,
    )

    assert json.loads(serialized) == output


def test_business_determinism(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Produce identical output across repeated executions."""

    first = business.build_business_explanations(
        shap_result,
        0.5,
        lime_results,
    )

    second = business.build_business_explanations(
        shap_result,
        0.5,
        lime_results,
    )

    assert first == second


def test_lime_input_order_independence(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Align evidence by customer ID instead of input order."""

    first = business.build_business_explanations(
        shap_result,
        0.5,
        lime_results,
    )

    second = business.build_business_explanations(
        shap_result,
        0.5,
        tuple(reversed(lime_results)),
    )

    assert first == second


def test_original_shap_preservation(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Ensure explanation generation does not mutate SHAP data."""

    values = shap_result.values.copy()

    feature_values = shap_result.feature_values.copy()

    probabilities = shap_result.probabilities.copy()

    business.build_business_explanations(
        shap_result,
        0.5,
        lime_results,
    )

    np.testing.assert_array_equal(
        shap_result.values,
        values,
    )

    np.testing.assert_array_equal(
        shap_result.feature_values,
        feature_values,
    )

    np.testing.assert_array_equal(
        shap_result.probabilities,
        probabilities,
    )


@pytest.mark.parametrize(
    "count",
    [0, 1, 2],
)
def test_missing_lime_explanations(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
    count: int,
) -> None:
    """Reject incomplete representative evidence."""

    with pytest.raises(ValueError):
        business.build_business_explanations(
            shap_result,
            0.5,
            lime_results[:count],
        )


def test_duplicate_lime_customers(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Reject duplicate customer evidence."""

    with pytest.raises(ValueError):
        business.build_business_explanations(
            shap_result,
            0.5,
            (
                lime_results[0],
                lime_results[0],
                lime_results[2],
            ),
        )


def test_lime_customer_coverage_mismatch(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Reject evidence belonging to unrelated customers."""

    invalid = replace(
        lime_results[2],
        customer_id=999,
    )

    with pytest.raises(ValueError):
        business.build_business_explanations(
            shap_result,
            0.5,
            (
                lime_results[0],
                lime_results[1],
                invalid,
            ),
        )


def test_invalid_batch_evidence_type(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
) -> None:
    """Reject unsupported evidence within a batch."""

    with pytest.raises(TypeError):
        business.build_business_explanations(
            shap_result,
            0.5,
            (
                lime_results[0],
                lime_results[1],
                None,
            ),
        )
