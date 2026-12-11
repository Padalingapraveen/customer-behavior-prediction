"""Integration tests for actual SHAP and LIME comparisons."""

import numpy as np
import pytest

from src.explainability.lime_comparison import (
    align_shap_features,
    compare_all_customers,
    summarize_comparisons,
)
from src.explainability.lime_dataset import (
    load_lime_prepared_data,
)
from src.explainability.lime_engine import (
    explain_lime_customers,
    get_lime_settings,
)
from src.explainability.shap_engine import (
    calculate_shap_explanations,
)
from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


REPRESENTATIVES = (
    ("low_risk", 13408),
    ("high_risk", 14637),
    ("borderline", 16305),
)

EXPECTED_RESULTS = {
    13408: {
        "probability": 0.11140548565431138,
        "overlap_count": 9,
        "overlap_percentage": 90.0,
        "jaccard": 0.8181818181818182,
        "comparable_count": 9,
        "matching_count": 9,
        "direction_agreement": 100.0,
        "rank_correlation": 0.75,
        "shap_dominant": "numeric__engagement_score",
        "lime_dominant": "numeric__engagement_score",
        "dominant_agreement": True,
        "fidelity": 0.5964475289883149,
        "approximation_error": 0.12047553906099692,
        "classification_agreement": True,
    },
    14637: {
        "probability": 0.9004781033761237,
        "overlap_count": 7,
        "overlap_percentage": 70.0,
        "jaccard": 0.5384615384615384,
        "comparable_count": 7,
        "matching_count": 7,
        "direction_agreement": 100.0,
        "rank_correlation": 0.8928571428571429,
        "shap_dominant": "numeric__engagement_score",
        "lime_dominant": "numeric__recency_days",
        "dominant_agreement": False,
        "fidelity": 0.43731895687875055,
        "approximation_error": 0.027073936364508056,
        "classification_agreement": True,
    },
    16305: {
        "probability": 0.4975657713049483,
        "overlap_count": 8,
        "overlap_percentage": 80.0,
        "jaccard": 0.6666666666666666,
        "comparable_count": 8,
        "matching_count": 7,
        "direction_agreement": 87.5,
        "rank_correlation": 0.7857142857142858,
        "shap_dominant": "numeric__recency_days",
        "lime_dominant": "numeric__recency_days",
        "dominant_agreement": True,
        "fidelity": 0.2485978687319952,
        "approximation_error": 0.05969171880699453,
        "classification_agreement": False,
    },
}


@pytest.fixture(scope="module")
def comparison_context():
    """Prepare actual explanations and protect existing artifacts."""

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    assert len(protected_paths) >= 63

    try:
        data = load_lime_prepared_data()

        settings = get_lime_settings(
            len(data.schema.compact_feature_names)
        )

        shap_result = calculate_shap_explanations(
            data.shap_data
        )

        lime_results = explain_lime_customers(
            data=data,
            representatives=REPRESENTATIVES,
            settings=settings,
        )

        comparisons = compare_all_customers(
            shap_result=shap_result,
            lime_results=lime_results,
            schema=data.schema,
            top_k=settings.num_features,
        )

        yield {
            "data": data,
            "settings": settings,
            "shap_result": shap_result,
            "lime_results": lime_results,
            "comparisons": comparisons,
        }

    finally:
        verify_file_integrity(protected_hashes)

        assert set(
            get_shap_protected_paths()
        ) == set(protected_paths)


@pytest.fixture(scope="module")
def comparisons(comparison_context):
    """Return actual customer comparisons."""

    return comparison_context["comparisons"]


@pytest.fixture(scope="module")
def summary(comparisons):
    """Return aggregate comparison metrics."""

    return summarize_comparisons(comparisons)


def test_comparison_count(comparisons):
    """Verify all representative customers are compared."""

    assert len(comparisons) == 3


def test_customer_order(comparisons):
    """Preserve representative customer ordering."""

    assert tuple(
        (item.risk_type, item.customer_id)
        for item in comparisons
    ) == REPRESENTATIVES


def test_actual_feature_dimensions(comparison_context):
    """Verify original and compact feature dimensions."""

    data = comparison_context["data"]

    shap_result = comparison_context["shap_result"]

    assert shap_result.values.shape == (784, 60)

    assert len(data.schema.compact_feature_names) == 21

    assert len(data.schema.numeric_features) == 20

    assert len(data.schema.country_features) == 40


@pytest.mark.parametrize("index", range(3))
def test_original_probability(comparisons, index):
    """Preserve the original model prediction."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.churn_probability == pytest.approx(
        expected["probability"],
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_feature_counts(comparisons, index):
    """Verify the configured top-ten comparison."""

    result = comparisons[index]

    assert result.top_k == 10

    assert result.shap_feature_count == 10

    assert result.lime_feature_count == 10


@pytest.mark.parametrize("index", range(3))
def test_overlap_metrics(comparisons, index):
    """Reproduce diagnostic feature overlap metrics."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.overlap_count == (
        expected["overlap_count"]
    )

    assert result.overlap_percentage == pytest.approx(
        expected["overlap_percentage"]
    )


@pytest.mark.parametrize("index", range(3))
def test_jaccard_similarity(comparisons, index):
    """Reproduce diagnostic Jaccard similarity."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.jaccard_similarity == pytest.approx(
        expected["jaccard"],
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_direction_metrics(comparisons, index):
    """Verify actual contribution direction agreement."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.comparable_direction_count == (
        expected["comparable_count"]
    )

    assert result.matching_direction_count == (
        expected["matching_count"]
    )

    assert result.direction_agreement_percentage == (
        pytest.approx(
            expected["direction_agreement"],
            abs=1e-12,
            rel=0,
        )
    )


@pytest.mark.parametrize("index", range(3))
def test_rank_correlation(comparisons, index):
    """Reproduce diagnostic Spearman correlations."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.rank_correlation == pytest.approx(
        expected["rank_correlation"],
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_dominant_features(comparisons, index):
    """Verify the dominant feature of each method."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.shap_dominant_feature == (
        expected["shap_dominant"]
    )

    assert result.lime_dominant_feature == (
        expected["lime_dominant"]
    )

    assert result.dominant_feature_agreement is (
        expected["dominant_agreement"]
    )


@pytest.mark.parametrize("index", range(3))
def test_lime_quality_preservation(comparisons, index):
    """Preserve actual local surrogate quality metrics."""

    result = comparisons[index]

    expected = EXPECTED_RESULTS[result.customer_id]

    assert result.lime_fidelity_r2 == pytest.approx(
        expected["fidelity"],
        abs=1e-8,
        rel=0,
    )

    assert result.lime_approximation_error == (
        pytest.approx(
            expected["approximation_error"],
            abs=1e-8,
            rel=0,
        )
    )

    assert result.lime_classification_agreement is (
        expected["classification_agreement"]
    )


@pytest.mark.parametrize("index", range(3))
def test_feature_union(comparisons, index):
    """Verify shared and method-specific feature counts."""

    result = comparisons[index]

    shared = [
        item
        for item in result.features
        if item.membership == "shared"
    ]

    shap_only = [
        item
        for item in result.features
        if item.membership == "shap_only"
    ]

    lime_only = [
        item
        for item in result.features
        if item.membership == "lime_only"
    ]

    assert len(shared) == result.overlap_count

    assert len(shap_only) == (
        10 - result.overlap_count
    )

    assert len(lime_only) == (
        10 - result.overlap_count
    )

    assert len(result.features) == (
        20 - result.overlap_count
    )

    names = [
        item.feature_name
        for item in result.features
    ]

    assert len(set(names)) == len(names)


@pytest.mark.parametrize("index", range(3))
def test_feature_rank_integrity(comparisons, index):
    """Verify complete rankings for both methods."""

    result = comparisons[index]

    shap_ranks = sorted(
        item.shap_rank
        for item in result.features
        if item.shap_rank is not None
    )

    lime_ranks = sorted(
        item.lime_rank
        for item in result.features
        if item.lime_rank is not None
    )

    assert shap_ranks == list(range(1, 11))

    assert lime_ranks == list(range(1, 11))


@pytest.mark.parametrize("index", range(3))
def test_missing_feature_values(comparisons, index):
    """Represent unselected features as unavailable."""

    for item in comparisons[index].features:

        if item.membership == "shap_only":

            assert item.shap_rank is not None

            assert item.shap_value is not None

            assert item.lime_rank is None

            assert item.lime_weight is None

            assert item.direction_agreement is None

        elif item.membership == "lime_only":

            assert item.lime_rank is not None

            assert item.lime_weight is not None

            assert item.shap_rank is None

            assert item.shap_value is None

            assert item.direction_agreement is None

        else:

            assert item.membership == "shared"

            assert item.shap_rank is not None

            assert item.lime_rank is not None

            assert item.shap_value is not None

            assert item.lime_weight is not None


@pytest.mark.parametrize("index", range(3))
def test_country_aggregation(
    comparison_context,
    index,
):
    """Verify country aggregation preserves SHAP contributions."""

    data = comparison_context["data"]

    shap_result = comparison_context["shap_result"]

    result = comparison_context["comparisons"][index]

    row_index = shap_result.customer_ids.index(
        result.customer_id
    )

    original = shap_result.values[row_index]

    aligned = align_shap_features(
        shap_result.feature_names,
        original,
        data.schema,
    )

    assert len(aligned) == 21

    assert aligned["country"] == 0.0

    assert sum(aligned.values()) == pytest.approx(
        original.sum(),
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_original_contribution_preservation(
    comparison_context,
    index,
):
    """Verify comparison does not alter either method's values."""

    data = comparison_context["data"]

    shap_result = comparison_context["shap_result"]

    lime_result = comparison_context["lime_results"][index]

    result = comparison_context["comparisons"][index]

    aligned = align_shap_features(
        shap_result.feature_names,
        shap_result.values[lime_result.row_index],
        data.schema,
    )

    lime_values = {
        item.feature_name: item.weight
        for item in lime_result.contributions
    }

    for item in result.features:

        if item.shap_value is not None:

            assert item.shap_value == (
                aligned[item.feature_name]
            )

        if item.lime_weight is not None:

            assert item.lime_weight == (
                lime_values[item.feature_name]
            )


def test_borderline_direction_disagreement(comparisons):
    """Preserve the actual conflicting contribution directions."""

    result = comparisons[2]

    assert result.customer_id == 16305

    disagreements = [
        item
        for item in result.features
        if item.direction_agreement is False
    ]

    assert len(disagreements) == 1

    feature = disagreements[0]

    assert feature.feature_name == (
        "numeric__purchase_frequency_trend"
    )

    assert feature.shap_rank == 3

    assert feature.lime_rank == 5

    assert feature.shap_value < 0

    assert feature.lime_weight > 0


def test_borderline_classification_disagreement(comparisons):
    """Ensure the original prediction remains authoritative."""

    result = comparisons[2]

    assert result.customer_id == 16305

    assert result.churn_probability < 0.5

    assert result.lime_classification_agreement is False


def test_total_feature_comparisons(comparisons):
    """Verify the complete feature comparison inventory."""

    assert sum(
        len(item.features)
        for item in comparisons
    ) == 36

    assert sum(
        item.overlap_count
        for item in comparisons
    ) == 24


def test_total_direction_agreement(comparisons):
    """Verify total matching and conflicting directions."""

    comparable = sum(
        item.comparable_direction_count
        for item in comparisons
    )

    matching = sum(
        item.matching_direction_count
        for item in comparisons
    )

    assert comparable == 24

    assert matching == 23

    assert comparable - matching == 1


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("customer_count", 3),
        ("mean_overlap_count", 8.0),
        ("mean_overlap_percentage", 80.0),
        ("mean_jaccard_similarity", 0.6744366744366744),
        ("mean_direction_agreement", 95.83333333333333),
        ("pooled_direction_agreement", 95.83333333333333),
        ("mean_rank_correlation", 0.8095238095238096),
        ("dominant_feature_matches", 2),
        ("mean_lime_fidelity", 0.4274547848663535),
        ("mean_lime_approximation_error", 0.06908039807749984),
        ("lime_classification_matches", 2),
    ],
)
def test_aggregate_metrics(summary, metric, expected):
    """Reproduce all verified aggregate diagnostic metrics."""

    assert summary[metric] == pytest.approx(
        expected,
        abs=1e-8,
        rel=0,
    )


def test_deterministic_comparison(comparison_context):
    """Ensure identical explanations produce identical comparisons."""

    data = comparison_context["data"]

    repeated = compare_all_customers(
        shap_result=comparison_context["shap_result"],
        lime_results=comparison_context["lime_results"],
        schema=data.schema,
        top_k=comparison_context["settings"].num_features,
    )

    assert repeated == comparison_context["comparisons"]


def test_input_preservation(comparison_context):
    """Ensure comparison does not mutate explanation inputs."""

    data = comparison_context["data"]

    shap_result = comparison_context["shap_result"]

    original_shap = shap_result.values.copy()

    original_probabilities = (
        shap_result.probabilities.copy()
    )

    original_training = data.training_reference.copy()

    original_validation = data.validation_features.copy()

    compare_all_customers(
        shap_result=shap_result,
        lime_results=comparison_context["lime_results"],
        schema=data.schema,
        top_k=comparison_context["settings"].num_features,
    )

    np.testing.assert_array_equal(
        shap_result.values,
        original_shap,
    )

    np.testing.assert_array_equal(
        shap_result.probabilities,
        original_probabilities,
    )

    np.testing.assert_array_equal(
        data.training_reference,
        original_training,
    )

    np.testing.assert_array_equal(
        data.validation_features,
        original_validation,
    )