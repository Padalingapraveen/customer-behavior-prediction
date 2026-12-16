"""Permanent integration tests for individual LIME explanations."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from frontend.customer_lime_service import (
    explain_customer_lime,
    prepare_individual_lime_data,
)
from frontend.customer_service import search_customer
from src.models.ensemble_pipeline import verify_split_manifest
from src.models.splitter import split_dataset
pytest_plugins = [
    "tests.test_customer_explanation_service",
]

@pytest.fixture(scope="module")
def historical_splits(historical_dataset):
    """Restore and verify the official customer partitions."""
    splits = split_dataset(
        historical_dataset.copy(deep=True)
    )
    verify_split_manifest(splits)
    return splits


@pytest.mark.parametrize(
    ("customer_id", "partition"),
    [
        (14096, "train"),
        (13408, "validation"),
        (12348, "test"),
    ],
)
def test_individual_lime_preparation(
    customer_snapshot,
    historical_dataset,
    historical_splits,
    customer_id,
    partition,
):
    """Verify training-only references across all partitions."""
    database, customers = customer_snapshot

    customer = search_customer(
        database, customers, customer_id
    )

    prepared = prepare_individual_lime_data(
        customer, historical_dataset
    )

    expected_ids = tuple(
        int(value)
        for value in historical_splits["train"][
            "customer_id"
        ]
    )

    assert prepared.training_customer_ids == expected_ids

    assert prepared.training_reference.shape == (
        3656, 21
    )

    assert prepared.validation_features.shape == (
        1, 21
    )

    assert customer_id in set(
        historical_splits[partition]["customer_id"]
    )

    assert (
        customer_id in prepared.training_customer_ids
    ) == (partition == "train")

    assert np.isfinite(
        prepared.training_reference
    ).all()

    probabilities = prepared.predict_proba(
        prepared.validation_features
    )

    assert probabilities.shape == (1, 2)

    assert probabilities[0, 1] == pytest.approx(
        customer.profile["churn_probability"],
        abs=1e-10,
        rel=0,
    )


@pytest.mark.parametrize(
    "customer_id",
    [
        13408,
        14637,
        16305,
        14096,
        12346,
        12368,
        12348,
    ],
)
def test_individual_lime_explanation(
    customer_snapshot,
    historical_dataset,
    customer_id,
):
    """Verify individual explanation and comparison consistency."""
    database, customers = customer_snapshot

    customer = search_customer(
        database, customers, customer_id
    )

    result, comparison = explain_customer_lime(
        customer, historical_dataset
    )

    assert result.customer_id == customer_id
    assert comparison.customer_id == customer_id

    assert result.row_index == 0
    assert result.num_samples == 5000
    assert len(result.contributions) == 10

    assert result.predicted_class == (
        customer.profile["churn_class"]
    )

    assert result.churn_probability == pytest.approx(
        customer.profile["churn_probability"],
        abs=1e-10,
        rel=0,
    )

    assert result.reconstruction_error <= 1e-10

    assert np.isfinite([
        result.local_prediction,
        result.fidelity_r2,
        result.approximation_error,
    ]).all()

    assert result.fidelity_r2 <= 1.0 + 1e-12

    assert result.approximation_error == pytest.approx(
        abs(
            result.churn_probability
            - result.local_prediction
        )
    )

    assert result.classification_agreement == (
        result.predicted_class
        == result.local_predicted_class
    )

    assert [
        item.rank for item in result.contributions
    ] == list(range(1, 11))

    assert len({
        item.feature_name
        for item in result.contributions
    }) == 10

    magnitudes = [
        abs(item.weight)
        for item in result.contributions
    ]

    assert magnitudes == sorted(
        magnitudes, reverse=True
    )

    assert comparison.top_k == 10

    assert 0 <= comparison.overlap_count <= 10

    assert comparison.overlap_percentage == (
        comparison.overlap_count * 10
    )

    assert comparison.churn_probability == pytest.approx(
        result.churn_probability
    )

    if comparison.direction_agreement_percentage is not None:
        assert (
            0 <= comparison.direction_agreement_percentage
            <= 100
        )


def test_borderline_disagreement(
    customer_snapshot,
    historical_dataset,
):
    """Preserve the classifier decision when LIME disagrees."""
    database, customers = customer_snapshot

    customer = search_customer(
        database, customers, 16305
    )

    result, comparison = explain_customer_lime(
        customer, historical_dataset
    )

    assert result.churn_probability == pytest.approx(
        0.4975657713049483,
        abs=1e-10,
        rel=0,
    )

    assert result.local_prediction == pytest.approx(
        0.5572574901119428,
        abs=1e-6,
        rel=0,
    )

    assert result.predicted_class == 0
    assert result.local_predicted_class == 1

    assert not result.classification_agreement
    assert not comparison.lime_classification_agreement


def test_deterministic_explanation(
    scored_customer,
    historical_dataset,
):
    """Verify repeatability under identical inputs and settings."""
    first, first_comparison = explain_customer_lime(
        scored_customer, historical_dataset
    )

    second, second_comparison = explain_customer_lime(
        scored_customer, historical_dataset
    )

    assert first == second
    assert first_comparison == second_comparison


@pytest.mark.parametrize(
    "customer_id",
    [12367, 18288],
)
def test_ineligible_customer(
    customer_snapshot,
    historical_dataset,
    customer_id,
):
    """Reject customers without an eligible stored prediction."""
    database, customers = customer_snapshot

    customer = search_customer(
        database, customers, customer_id
    )

    with pytest.raises(
        ValueError,
        match="A scored customer is required",
    ):
        explain_customer_lime(
            customer, historical_dataset
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "churn_model_name",
            "random_forest",
            "Stored churn model provenance mismatch",
        ),
        (
            "churn_experiment_id",
            "invalid",
            "Stored churn model provenance mismatch",
        ),
        (
            "churn_probability",
            0.1,
            "Stored churn prediction could not be reproduced",
        ),
        (
            "prediction_date",
            "2012-01-01",
            "Stored prediction does not match",
        ),
    ],
)
def test_invalid_prediction_provenance(
    scored_customer,
    historical_dataset,
    field,
    value,
    message,
):
    """Reject inconsistent historical or model metadata."""
    profile = scored_customer.profile.copy()
    profile[field] = value

    customer = replace(
        scored_customer,
        profile=profile,
    )

    with pytest.raises(ValueError, match=message):
        explain_customer_lime(
            customer, historical_dataset
        )


def test_dataset_preservation(
    scored_customer,
    historical_dataset,
):
    """Ensure the explanation leaves historical inputs unchanged."""
    original = historical_dataset.copy(deep=True)

    explain_customer_lime(
        scored_customer, historical_dataset
    )

    pd.testing.assert_frame_equal(
        original,
        historical_dataset,
    )
