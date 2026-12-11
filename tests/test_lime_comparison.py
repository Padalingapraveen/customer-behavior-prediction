"""Unit tests for SHAP and LIME comparative analysis."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.explainability.lime_comparison import (
    align_shap_features,
    build_feature_comparisons,
    calculate_rank_correlation,
    compare_all_customers,
    compare_customer_explanations,
    compare_directions,
    rank_shap_features,
    summarize_comparisons,
)
from src.explainability.lime_dataset import (
    build_lime_schema,
)
from src.explainability.lime_engine import (
    LimeCustomerExplanation,
    LimeFeatureContribution,
)


@pytest.fixture
def schema():
    """Create a synthetic compact feature schema."""

    return build_lime_schema(
        (
            "numeric__recency_days",
            "numeric__engagement_score",
            "numeric__frequency",
            "country__country_United Kingdom",
            "country__country_France",
        )
    )


@pytest.fixture
def shap_result(schema):
    """Create synthetic SHAP explanation results."""

    return SimpleNamespace(
        customer_ids=(101,),
        feature_names=schema.feature_names,
        values=np.array([
            [-0.8, 0.4, -0.2, 0.1, -0.05]
        ]),
        probabilities=np.array([0.4]),
    )


@pytest.fixture
def lime_result():
    """Create a synthetic LIME explanation."""

    return LimeCustomerExplanation(
        customer_id=101,
        risk_type="borderline",
        row_index=0,
        churn_probability=0.4,
        predicted_class=0,
        threshold=0.5,
        local_prediction=0.45,
        local_predicted_class=0,
        classification_agreement=True,
        intercept=0.55,
        fidelity_r2=0.6,
        approximation_error=0.05,
        reconstruction_error=0.0,
        num_samples=5000,
        contributions=(
            LimeFeatureContribution(
                rank=1,
                feature_index=0,
                feature_name="numeric__recency_days",
                feature_value=20.0,
                rule="recency <= 51",
                weight=-0.2,
                direction="decreases_churn_score",
            ),
            LimeFeatureContribution(
                rank=2,
                feature_index=1,
                feature_name="numeric__engagement_score",
                feature_value=40.0,
                rule="engagement <= 48.73",
                weight=0.1,
                direction="increases_churn_score",
            ),
        ),
    )


def test_feature_alignment(schema):
    """Aggregate country indicators without losing contributions."""

    values = np.array([
        -0.8, 0.4, -0.2, 0.1, -0.05
    ])

    result = align_shap_features(
        schema.feature_names,
        values,
        schema,
    )

    assert tuple(result) == schema.compact_feature_names

    assert len(result) == 4

    assert result["country"] == pytest.approx(0.05)

    assert sum(result.values()) == pytest.approx(
        values.sum()
    )


def test_country_contribution_cancellation(schema):
    """Preserve a zero country contribution after cancellation."""

    result = align_shap_features(
        schema.feature_names,
        np.array([0.1, 0.2, 0.3, 0.5, -0.5]),
        schema,
    )

    assert result["country"] == 0.0


def test_invalid_schema_order(schema):
    """Reject incorrectly ordered SHAP features."""

    with pytest.raises(ValueError):
        align_shap_features(
            tuple(reversed(schema.feature_names)),
            np.zeros(5),
            schema,
        )


@pytest.mark.parametrize(
    "values",
    [
        np.zeros(4),
        np.zeros((1, 5)),
        np.array([0, 0, 0, 0, np.nan]),
        np.array([0, 0, 0, 0, np.inf]),
    ],
)
def test_invalid_shap_values(schema, values):
    """Reject malformed contribution arrays."""

    with pytest.raises(ValueError):
        align_shap_features(
            schema.feature_names,
            values,
            schema,
        )


def test_shap_ranking():
    """Rank features by absolute magnitude."""

    result = rank_shap_features(
        {
            "a": 0.1,
            "b": -0.8,
            "c": 0.4,
        },
        2,
    )

    assert list(result) == ["b", "c"]


def test_deterministic_tie_ranking():
    """Use alphabetical ordering for equal magnitudes."""

    result = rank_shap_features(
        {
            "b": -0.5,
            "a": 0.5,
        },
        2,
    )

    assert list(result) == ["a", "b"]


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 4, 1.5, True],
)
def test_invalid_top_k(top_k):
    """Reject unsupported top-k values."""

    with pytest.raises(ValueError):
        rank_shap_features(
            {"a": 0.1, "b": 0.2},
            top_k,
        )


def test_empty_shap_ranking():
    """Reject an empty contribution dictionary."""

    with pytest.raises(ValueError):
        rank_shap_features({}, 1)


def test_nonfinite_shap_ranking():
    """Reject non-finite contribution magnitudes."""

    with pytest.raises(ValueError):
        rank_shap_features(
            {"a": np.nan},
            1,
        )


@pytest.mark.parametrize(
    "shap_value,lime_weight,expected",
    [
        (0.5, 0.2, True),
        (-0.5, -0.2, True),
        (0.5, -0.2, False),
        (-0.5, 0.2, False),
        (0.0, 0.2, None),
        (0.5, 0.0, None),
        (0.0, 0.0, None),
    ],
)
def test_direction_comparison(
    shap_value,
    lime_weight,
    expected,
):
    """Compare signs while excluding zero contributions."""

    assert compare_directions(
        shap_value,
        lime_weight,
    ) is expected


@pytest.mark.parametrize(
    "shap_value,lime_weight",
    [
        (np.nan, 0.2),
        (0.5, np.inf),
        (-np.inf, 0.0),
    ],
)
def test_invalid_direction_values(
    shap_value,
    lime_weight,
):
    """Reject non-finite comparison inputs."""

    with pytest.raises(ValueError):
        compare_directions(
            shap_value,
            lime_weight,
        )


def test_identical_rank_correlation():
    """Return positive one for identical rankings."""

    result = calculate_rank_correlation(
        {"a": 1, "b": 2, "c": 3},
        {"a": 1, "b": 2, "c": 3},
    )

    assert result == pytest.approx(1.0)


def test_reverse_rank_correlation():
    """Return negative one for reversed rankings."""

    result = calculate_rank_correlation(
        {"a": 1, "b": 2, "c": 3},
        {"a": 3, "b": 2, "c": 1},
    )

    assert result == pytest.approx(-1.0)


def test_no_common_rank_features():
    """Return None when no features are shared."""

    assert calculate_rank_correlation(
        {"a": 1},
        {"b": 1},
    ) is None


def test_single_common_rank_feature():
    """Return None for insufficient shared features."""

    assert calculate_rank_correlation(
        {"a": 1, "b": 2},
        {"a": 1, "c": 2},
    ) is None


@pytest.mark.parametrize(
    "shap_ranks,lime_ranks",
    [
        (
            {"a": 1, "b": 1},
            {"a": 1, "b": 2},
        ),
        (
            {"a": 1, "b": 2},
            {"a": 1, "b": 1},
        ),
    ],
)
def test_duplicate_ranks(
    shap_ranks,
    lime_ranks,
):
    """Reject ambiguous rank assignments."""

    with pytest.raises(ValueError):
        calculate_rank_correlation(
            shap_ranks,
            lime_ranks,
        )


def test_feature_membership():
    """Identify shared and method-specific features."""

    result = build_feature_comparisons(
        {"a": -0.5, "b": 0.2},
        {"a": -0.1, "c": 0.05},
    )

    assert len(result) == 3

    assert result[0].membership == "shared"

    assert result[0].direction_agreement is True

    assert result[1].membership == "shap_only"

    assert result[1].lime_rank is None

    assert result[1].lime_weight is None

    assert result[2].membership == "lime_only"

    assert result[2].shap_rank is None

    assert result[2].shap_value is None


def test_feature_direction_disagreement():
    """Preserve opposite contribution directions."""

    result = build_feature_comparisons(
        {"a": -0.5},
        {"a": 0.2},
    )

    assert result[0].direction_agreement is False


def test_feature_zero_direction():
    """Treat zero contributions as non-comparable."""

    result = build_feature_comparisons(
        {"a": 0.0},
        {"a": 0.2},
    )

    assert result[0].direction_agreement is None


@pytest.mark.parametrize(
    "shap_top,lime_top",
    [
        ({}, {"a": 0.2}),
        ({"a": 0.2}, {}),
        ({"a": np.nan}, {"a": 0.2}),
    ],
)
def test_invalid_feature_comparisons(
    shap_top,
    lime_top,
):
    """Reject empty or invalid feature comparisons."""

    with pytest.raises(ValueError):
        build_feature_comparisons(
            shap_top,
            lime_top,
        )


def test_customer_comparison(
    shap_result,
    lime_result,
    schema,
):
    """Calculate complete customer comparison metrics."""

    result = compare_customer_explanations(
        shap_result,
        lime_result,
        schema,
        top_k=2,
    )

    assert result.customer_id == 101

    assert result.overlap_count == 2

    assert result.overlap_percentage == 100.0

    assert result.jaccard_similarity == 1.0

    assert result.comparable_direction_count == 2

    assert result.matching_direction_count == 2

    assert result.direction_agreement_percentage == 100.0

    assert result.rank_correlation == pytest.approx(1.0)

    assert result.dominant_feature_agreement is True

    assert result.lime_fidelity_r2 == 0.6

    assert result.churn_probability == 0.4


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", 999),
        ("row_index", 1),
        ("churn_probability", 0.8),
        ("fidelity_r2", np.nan),
        ("approximation_error", -0.1),
        ("contributions", ()),
    ],
)
def test_invalid_customer_comparison(
    shap_result,
    lime_result,
    schema,
    field,
    value,
):
    """Reject inconsistent customer explanation inputs."""

    invalid = replace(
        lime_result,
        **{field: value},
    )

    with pytest.raises(ValueError):
        compare_customer_explanations(
            shap_result,
            invalid,
            schema,
            top_k=2,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("rank", 3),
        ("feature_name", "unknown_feature"),
        ("weight", np.nan),
        ("weight", 0.9),
    ],
)
def test_invalid_lime_contribution(
    shap_result,
    lime_result,
    schema,
    field,
    value,
):
    """Reject malformed LIME contributions."""

    invalid_item = replace(
        lime_result.contributions[1],
        **{field: value},
    )

    invalid = replace(
        lime_result,
        contributions=(
            lime_result.contributions[0],
            invalid_item,
        ),
    )

    with pytest.raises(ValueError):
        compare_customer_explanations(
            shap_result,
            invalid,
            schema,
            top_k=2,
        )


def test_duplicate_lime_features(
    shap_result,
    lime_result,
    schema,
):
    """Reject repeated LIME feature names."""

    invalid_item = replace(
        lime_result.contributions[1],
        feature_name="numeric__recency_days",
    )

    invalid = replace(
        lime_result,
        contributions=(
            lime_result.contributions[0],
            invalid_item,
        ),
    )

    with pytest.raises(ValueError):
        compare_customer_explanations(
            shap_result,
            invalid,
            schema,
            top_k=2,
        )


def test_multiple_comparisons(
    shap_result,
    lime_result,
    schema,
):
    """Generate customer comparisons as a tuple."""

    results = compare_all_customers(
        shap_result,
        (lime_result,),
        schema,
        top_k=2,
    )

    assert len(results) == 1

    assert results[0].customer_id == 101


def test_empty_customer_comparisons(
    shap_result,
    schema,
):
    """Reject an empty explanation collection."""

    with pytest.raises(ValueError):
        compare_all_customers(
            shap_result,
            (),
            schema,
            top_k=2,
        )


def test_duplicate_customers(
    shap_result,
    lime_result,
    schema,
):
    """Reject duplicated customer comparisons."""

    with pytest.raises(ValueError):
        compare_all_customers(
            shap_result,
            (lime_result, lime_result),
            schema,
            top_k=2,
        )


def test_comparison_summary(
    shap_result,
    lime_result,
    schema,
):
    """Verify aggregate comparison metrics."""

    results = compare_all_customers(
        shap_result,
        (lime_result,),
        schema,
        top_k=2,
    )

    summary = summarize_comparisons(results)

    assert summary["customer_count"] == 1

    assert summary["mean_overlap_count"] == 2.0

    assert summary["mean_overlap_percentage"] == 100.0

    assert summary["mean_jaccard_similarity"] == 1.0

    assert summary["mean_direction_agreement"] == 100.0

    assert summary["pooled_direction_agreement"] == 100.0

    assert summary["mean_rank_correlation"] == pytest.approx(
        1.0
    )

    assert summary["dominant_feature_matches"] == 1

    assert summary["mean_lime_fidelity"] == 0.6

    assert summary["lime_classification_matches"] == 1


def test_undefined_summary_metrics(
    shap_result,
    lime_result,
    schema,
):
    """Preserve undefined direction and rank metrics."""

    result = compare_customer_explanations(
        shap_result,
        lime_result,
        schema,
        top_k=2,
    )

    modified = replace(
        result,
        direction_agreement_percentage=None,
        comparable_direction_count=0,
        matching_direction_count=0,
        rank_correlation=None,
    )

    summary = summarize_comparisons(
        (modified,)
    )

    assert summary["mean_direction_agreement"] is None

    assert summary["pooled_direction_agreement"] is None

    assert summary["mean_rank_correlation"] is None


def test_empty_summary():
    """Reject an empty comparison summary."""

    with pytest.raises(ValueError):
        summarize_comparisons(())