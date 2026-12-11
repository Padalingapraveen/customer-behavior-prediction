"""Integration tests for the actual trained model LIME explanations."""

import numpy as np
import pytest

from src.explainability.lime_dataset import (
    LimePreparedData,
    load_lime_prepared_data,
)
from src.explainability.lime_engine import (
    LimeCustomerExplanation,
    explain_lime_customer,
    explain_lime_customers,
    get_lime_settings,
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
        "local_prediction": 0.2318810247153083,
        "intercept": 0.7005383261851219,
        "fidelity": 0.5964475289883149,
        "error": 0.12047553906099692,
        "predicted_class": 0,
        "local_predicted_class": 0,
        "agreement": True,
        "dominant_feature": "numeric__engagement_score",
        "dominant_direction": "decreases_churn_score",
    },
    14637: {
        "probability": 0.9004781033761237,
        "local_prediction": 0.8734041670116156,
        "intercept": 0.4876949666319019,
        "fidelity": 0.43731895687875055,
        "error": 0.027073936364508056,
        "predicted_class": 1,
        "local_predicted_class": 1,
        "agreement": True,
        "dominant_feature": "numeric__recency_days",
        "dominant_direction": "increases_churn_score",
    },
    16305: {
        "probability": 0.4975657713049483,
        "local_prediction": 0.5572574901119428,
        "intercept": 0.5944136144841905,
        "fidelity": 0.2485978687319952,
        "error": 0.05969171880699453,
        "predicted_class": 0,
        "local_predicted_class": 1,
        "agreement": False,
        "dominant_feature": "numeric__recency_days",
        "dominant_direction": "decreases_churn_score",
    },
}


@pytest.fixture(scope="module")
def prepared_data() -> LimePreparedData:
    """Load actual model data and protect existing artifacts."""

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    assert len(protected_paths) >= 63

    try:
        yield load_lime_prepared_data()

    finally:
        verify_file_integrity(protected_hashes)

        assert set(
            get_shap_protected_paths()
        ) == set(protected_paths)


@pytest.fixture(scope="module")
def explanations(
    prepared_data: LimePreparedData,
) -> tuple[LimeCustomerExplanation, ...]:
    """Generate representative explanations once."""

    return explain_lime_customers(
        data=prepared_data,
        representatives=REPRESENTATIVES,
    )


def test_representative_count(explanations):
    """Verify all representative customers are explained."""

    assert len(explanations) == 3


def test_representative_order(explanations):
    """Preserve official representative customer ordering."""

    assert tuple(
        (item.risk_type, item.customer_id)
        for item in explanations
    ) == REPRESENTATIVES


@pytest.mark.parametrize("index", range(3))
def test_original_probability(
    explanations,
    index,
):
    """Verify original model probabilities remain unchanged."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    assert result.churn_probability == pytest.approx(
        expected["probability"],
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_local_prediction(
    explanations,
    index,
):
    """Reproduce the verified diagnostic surrogate prediction."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    assert result.local_prediction == pytest.approx(
        expected["local_prediction"],
        abs=1e-8,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_local_intercept(
    explanations,
    index,
):
    """Verify deterministic local surrogate intercepts."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    assert result.intercept == pytest.approx(
        expected["intercept"],
        abs=1e-8,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_local_fidelity(
    explanations,
    index,
):
    """Preserve actual local fidelity without artificial adjustment."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    assert np.isfinite(result.fidelity_r2)

    assert result.fidelity_r2 == pytest.approx(
        expected["fidelity"],
        abs=1e-8,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_approximation_error(
    explanations,
    index,
):
    """Verify actual surrogate approximation errors."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    assert result.approximation_error == pytest.approx(
        expected["error"],
        abs=1e-8,
        rel=0,
    )

    assert result.approximation_error == pytest.approx(
        abs(
            result.churn_probability
            - result.local_prediction
        ),
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("index", range(3))
def test_classification_decisions(
    explanations,
    index,
):
    """Verify original and surrogate classifications separately."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    assert result.threshold == 0.5

    assert result.predicted_class == (
        expected["predicted_class"]
    )

    assert result.local_predicted_class == (
        expected["local_predicted_class"]
    )

    assert result.classification_agreement == (
        expected["agreement"]
    )


@pytest.mark.parametrize("index", range(3))
def test_perturbation_sample_count(
    explanations,
    index,
):
    """Verify the configured perturbation sample count."""

    assert explanations[index].num_samples == 5000


@pytest.mark.parametrize("index", range(3))
def test_contribution_count(
    explanations,
    index,
):
    """Verify the configured explanation feature count."""

    assert len(
        explanations[index].contributions
    ) == 10


@pytest.mark.parametrize("index", range(3))
def test_contribution_ranking(
    explanations,
    index,
):
    """Verify descending absolute contribution ranking."""

    contributions = (
        explanations[index].contributions
    )

    assert [
        item.rank
        for item in contributions
    ] == list(range(1, 11))

    magnitudes = np.array([
        abs(item.weight)
        for item in contributions
    ])

    assert np.isfinite(magnitudes).all()

    assert (
        np.diff(magnitudes) <= 1e-12
    ).all()


@pytest.mark.parametrize("index", range(3))
def test_unique_contribution_features(
    explanations,
    index,
):
    """Ensure explanation features are unique and valid."""

    contributions = (
        explanations[index].contributions
    )

    indices = [
        item.feature_index
        for item in contributions
    ]

    assert len(set(indices)) == len(indices)

    assert all(
        0 <= value < 21
        for value in indices
    )


@pytest.mark.parametrize("index", range(3))
def test_feature_values_and_names(
    prepared_data,
    explanations,
    index,
):
    """Verify contributions refer to actual customer feature values."""

    result = explanations[index]

    instance = prepared_data.validation_features[
        result.row_index
    ]

    names = (
        prepared_data.schema.compact_feature_names
    )

    assert (
        prepared_data.shap_data.customer_ids[
            result.row_index
        ]
        == result.customer_id
    )

    for contribution in result.contributions:

        feature_index = contribution.feature_index

        assert contribution.feature_name == (
            names[feature_index]
        )

        assert contribution.feature_value == (
            instance[feature_index]
        )

        assert contribution.rule.strip()


@pytest.mark.parametrize("index", range(3))
def test_dominant_feature(
    explanations,
    index,
):
    """Verify the dominant feature from the diagnostic run."""

    result = explanations[index]

    expected = EXPECTED_RESULTS[
        result.customer_id
    ]

    dominant = result.contributions[0]

    assert dominant.feature_name == (
        expected["dominant_feature"]
    )

    assert dominant.direction == (
        expected["dominant_direction"]
    )


@pytest.mark.parametrize("index", range(3))
def test_contribution_directions(
    explanations,
    index,
):
    """Verify contribution directions match signed weights."""

    for item in explanations[index].contributions:

        if item.weight > 0:
            expected = "increases_churn_score"

        elif item.weight < 0:
            expected = "decreases_churn_score"

        else:
            expected = "neutral"

        assert item.direction == expected


@pytest.mark.parametrize("index", range(3))
def test_local_reconstruction(
    explanations,
    index,
):
    """Verify additive reconstruction of the local surrogate."""

    result = explanations[index]

    reconstructed = (
        result.intercept
        + sum(
            item.weight
            for item in result.contributions
        )
    )

    assert reconstructed == pytest.approx(
        result.local_prediction,
        abs=1e-10,
        rel=0,
    )

    assert result.reconstruction_error <= 1e-10


@pytest.mark.parametrize("index", range(3))
def test_deterministic_repeatability(
    prepared_data,
    explanations,
    index,
):
    """Reproduce explanations using fresh seeded explainers."""

    original = explanations[index]

    settings = get_lime_settings(
        len(
            prepared_data.schema.compact_feature_names
        )
    )

    repeated = explain_lime_customer(
        data=prepared_data,
        customer_id=original.customer_id,
        risk_type=original.risk_type,
        settings=settings,
    )

    assert repeated.customer_id == original.customer_id

    assert repeated.predicted_class == (
        original.predicted_class
    )

    assert repeated.classification_agreement == (
        original.classification_agreement
    )

    assert repeated.local_prediction == pytest.approx(
        original.local_prediction,
        abs=1e-12,
        rel=0,
    )

    assert repeated.fidelity_r2 == pytest.approx(
        original.fidelity_r2,
        abs=1e-12,
        rel=0,
    )

    assert [
        item.feature_index
        for item in repeated.contributions
    ] == [
        item.feature_index
        for item in original.contributions
    ]

    assert [
        item.rule
        for item in repeated.contributions
    ] == [
        item.rule
        for item in original.contributions
    ]

    np.testing.assert_allclose(
        [
            item.weight
            for item in repeated.contributions
        ],
        [
            item.weight
            for item in original.contributions
        ],
        atol=1e-12,
        rtol=0,
    )


def test_borderline_disagreement_preserved(
    explanations,
):
    """Ensure LIME never replaces the original model decision."""

    result = explanations[2]

    assert result.customer_id == 16305

    assert result.churn_probability < result.threshold

    assert result.local_prediction >= result.threshold

    assert result.predicted_class == 0

    assert result.local_predicted_class == 1

    assert result.classification_agreement is False


def test_disagreement_warning(
    prepared_data,
    caplog,
):
    """Verify classification disagreement produces a warning."""

    with caplog.at_level(
        "WARNING",
        logger="src.explainability.lime_engine",
    ):
        result = explain_lime_customer(
            data=prepared_data,
            customer_id=16305,
            risk_type="borderline",
        )

    assert result.classification_agreement is False

    assert "LIME classification disagreement" in (
        caplog.text
    )


def test_mean_local_fidelity(explanations):
    """Verify aggregate diagnostic fidelity."""

    mean_fidelity = np.mean([
        result.fidelity_r2
        for result in explanations
    ])

    assert mean_fidelity == pytest.approx(
        0.4274547848663535,
        abs=1e-8,
        rel=0,
    )


def test_mean_approximation_error(explanations):
    """Verify aggregate diagnostic approximation error."""

    mean_error = np.mean([
        result.approximation_error
        for result in explanations
    ])

    assert mean_error == pytest.approx(
        0.06908039807749984,
        abs=1e-8,
        rel=0,
    )


def test_input_matrices_preserved(prepared_data):
    """Ensure explanation generation does not mutate input data."""

    original_train = (
        prepared_data.training_reference.copy()
    )

    original_validation = (
        prepared_data.validation_features.copy()
    )

    explain_lime_customers(
        data=prepared_data,
        representatives=REPRESENTATIVES,
    )

    np.testing.assert_array_equal(
        prepared_data.training_reference,
        original_train,
    )

    np.testing.assert_array_equal(
        prepared_data.validation_features,
        original_validation,
    )