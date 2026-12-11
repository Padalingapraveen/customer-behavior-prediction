"""Unit tests for deterministic LIME explanation generation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.explainability.lime_dataset import (
    prepare_lime_data,
)
from src.explainability.lime_engine import (
    LimeSettings,
    build_feature_contributions,
    create_lime_explainer,
    explain_lime_customer,
    explain_lime_customers,
    get_contribution_direction,
    get_lime_settings,
    validate_lime_settings,
)


class DummyClassifier:
    """Provide deterministic binary probabilities for testing."""

    classes_ = np.array([0, 1])

    def predict_proba(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """Return probabilities based on synthetic features."""

        recency = frame[
            "numeric__recency_days"
        ].to_numpy()

        engagement = frame[
            "numeric__engagement_score"
        ].to_numpy()

        score = (
            0.015 * recency
            - 0.035 * engagement
        )

        probability = 1 / (
            1 + np.exp(-score)
        )

        return np.column_stack(
            (1 - probability, probability)
        )


@pytest.fixture
def settings():
    """Provide valid deterministic unit test settings."""

    return LimeSettings(
        random_seed=42,
        positive_class=1,
        num_samples=500,
        num_features=3,
        discretize_continuous=True,
        discretizer="quartile",
        sample_around_instance=True,
    )


@pytest.fixture
def prepared_data():
    """Create independent synthetic train and validation data."""

    rng = np.random.default_rng(42)

    names = (
        "numeric__recency_days",
        "numeric__engagement_score",
        "country__country_United Kingdom",
        "country__country_France",
    )

    countries = rng.integers(
        0,
        2,
        size=100,
    )

    train = pd.DataFrame(
        {
            names[0]: rng.uniform(1, 600, 100),
            names[1]: rng.uniform(1, 100, 100),
            names[2]: countries,
            names[3]: 1 - countries,
        }
    )

    validation = pd.DataFrame(
        [
            [10.0, 95.0, 1.0, 0.0],
            [550.0, 5.0, 1.0, 0.0],
            [100.0, 43.0, 0.0, 1.0],
        ],
        columns=names,
    )

    classifier = DummyClassifier()

    probabilities = classifier.predict_proba(
        validation
    )[:, 1]

    shap_data = SimpleNamespace(
        classifier=classifier,
        feature_names=names,
        transformed_features=validation,
        customer_ids=(101, 102, 103),
        probabilities=probabilities,
        threshold=0.5,
    )

    return prepare_lime_data(
        shap_data=shap_data,
        transformed_train=train,
        training_customer_ids=tuple(
            range(1000, 1100)
        ),
    )


def test_valid_settings(settings):
    """Accept valid explanation settings."""

    validate_lime_settings(
        settings,
        feature_count=3,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("random_seed", -1),
        ("random_seed", 2**32),
        ("random_seed", 1.5),
        ("random_seed", True),
        ("positive_class", 0),
        ("positive_class", True),
        ("num_samples", 1),
        ("num_samples", 10.5),
        ("num_features", 0),
        ("num_features", 4),
        ("num_features", True),
        ("discretize_continuous", False),
        ("discretize_continuous", "true"),
        ("discretizer", "unsupported"),
        ("sample_around_instance", 1),
    ],
)
def test_invalid_settings(
    settings,
    field,
    value,
):
    """Reject unsupported configuration values."""

    invalid = replace(
        settings,
        **{field: value},
    )

    with pytest.raises(ValueError):
        validate_lime_settings(
            invalid,
            feature_count=3,
        )


def test_configured_settings():
    """Verify the existing project configuration."""

    settings = get_lime_settings(
        feature_count=21
    )

    assert settings.random_seed == 42
    assert settings.positive_class == 1
    assert settings.num_samples == 5000
    assert settings.num_features == 10
    assert settings.discretizer == "quartile"


@pytest.mark.parametrize(
    "weight,expected",
    [
        (0.5, "increases_churn_score"),
        (-0.5, "decreases_churn_score"),
        (0.0, "neutral"),
    ],
)
def test_contribution_direction(
    weight,
    expected,
):
    """Verify signed contribution interpretation."""

    assert get_contribution_direction(
        weight
    ) == expected


@pytest.mark.parametrize(
    "weight",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_contribution_direction(weight):
    """Reject non-finite weights."""

    with pytest.raises(ValueError):
        get_contribution_direction(weight)


def test_create_explainer(
    prepared_data,
    settings,
):
    """Create a valid classification explainer."""

    explainer = create_lime_explainer(
        prepared_data,
        settings,
    )

    assert explainer.mode == "classification"

    assert explainer.class_names == [
        "Retained",
        "Churn",
    ]


def test_explainer_reference_preserved(
    prepared_data,
    settings,
):
    """Ensure explainer construction preserves training data."""

    original = (
        prepared_data.training_reference.copy()
    )

    create_lime_explainer(
        prepared_data,
        settings,
    )

    np.testing.assert_array_equal(
        prepared_data.training_reference,
        original,
    )


def test_build_feature_contributions(
    prepared_data,
):
    """Build ordered and correctly signed contributions."""

    contributions = build_feature_contributions(
        data=prepared_data,
        instance=prepared_data.validation_features[0],
        feature_weights=[
            (0, -0.3),
            (1, 0.2),
            (2, 0.0),
        ],
        rules=[
            ("recency rule", -0.3),
            ("engagement rule", 0.2),
            ("country rule", 0.0),
        ],
        max_features=3,
    )

    assert len(contributions) == 3

    assert contributions[0].rank == 1

    assert contributions[0].feature_name == (
        "numeric__recency_days"
    )

    assert contributions[0].direction == (
        "decreases_churn_score"
    )

    assert contributions[1].direction == (
        "increases_churn_score"
    )

    assert contributions[2].direction == "neutral"


@pytest.mark.parametrize(
    "weights,rules",
    [
        ([], []),
        ([(0, 0.2)], []),
        ([(3, 0.2)], [("rule", 0.2)]),
        ([(-1, 0.2)], [("rule", 0.2)]),
        ([(0.5, 0.2)], [("rule", 0.2)]),
        ([(0, np.nan)], [("rule", np.nan)]),
        ([(0, 0.2)], [("rule", np.inf)]),
        ([(0, 0.2)], [("rule", 0.3)]),
        ([(0, 0.2)], [("", 0.2)]),
        (
            [(0, 0.3), (0, 0.2)],
            [("rule1", 0.3), ("rule2", 0.2)],
        ),
        (
            [(0, 0.1), (1, 0.3)],
            [("rule1", 0.1), ("rule2", 0.3)],
        ),
    ],
)
def test_invalid_feature_contributions(
    prepared_data,
    weights,
    rules,
):
    """Reject malformed local explanation contributions."""

    with pytest.raises(ValueError):
        build_feature_contributions(
            data=prepared_data,
            instance=prepared_data.validation_features[0],
            feature_weights=weights,
            rules=rules,
            max_features=3,
        )


@pytest.mark.parametrize(
    "customer_id,risk_type",
    [
        (101, "low_risk"),
        (102, "high_risk"),
        (103, "borderline"),
    ],
)
def test_explain_customer(
    prepared_data,
    settings,
    customer_id,
    risk_type,
):
    """Generate valid explanations for synthetic customers."""

    result = explain_lime_customer(
        data=prepared_data,
        customer_id=customer_id,
        risk_type=risk_type,
        settings=settings,
    )

    assert result.customer_id == customer_id

    assert result.risk_type == risk_type

    assert result.num_samples == 500

    assert len(result.contributions) == 3

    assert np.isfinite(
        result.fidelity_r2
    )

    assert result.reconstruction_error <= 1e-10

    assert result.approximation_error == pytest.approx(
        abs(
            result.churn_probability
            - result.local_prediction
        )
    )

    assert result.predicted_class == int(
        result.churn_probability >= result.threshold
    )

    assert result.classification_agreement == (
        result.predicted_class
        == result.local_predicted_class
    )


def test_deterministic_explanation(
    prepared_data,
    settings,
):
    """Verify reproducibility using fresh seeded explainers."""

    first = explain_lime_customer(
        prepared_data,
        101,
        "low_risk",
        settings,
    )

    second = explain_lime_customer(
        prepared_data,
        101,
        "low_risk",
        settings,
    )

    assert first == second


def test_unknown_customer(
    prepared_data,
    settings,
):
    """Reject customers outside the validation partition."""

    with pytest.raises(
        ValueError,
        match="Customer not found",
    ):
        explain_lime_customer(
            prepared_data,
            999,
            "low_risk",
            settings,
        )


def test_invalid_risk_type(
    prepared_data,
    settings,
):
    """Reject unsupported representative risk labels."""

    with pytest.raises(
        ValueError,
        match="Unsupported customer risk type",
    ):
        explain_lime_customer(
            prepared_data,
            101,
            "invalid",
            settings,
        )


def test_multiple_customers(
    prepared_data,
    settings,
):
    """Explain all selected customers in the supplied order."""

    results = explain_lime_customers(
        prepared_data,
        (
            ("low_risk", 101),
            ("high_risk", 102),
            ("borderline", 103),
        ),
        settings,
    )

    assert len(results) == 3

    assert tuple(
        result.customer_id
        for result in results
    ) == (101, 102, 103)


@pytest.mark.parametrize(
    "representatives",
    [
        (),
        (
            ("low_risk", 101),
            ("high_risk", 101),
        ),
        (
            ("low_risk", 101),
            ("low_risk", 102),
        ),
    ],
)
def test_invalid_representatives(
    prepared_data,
    settings,
    representatives,
):
    """Reject empty or duplicated representative selections."""

    with pytest.raises(ValueError):
        explain_lime_customers(
            prepared_data,
            representatives,
            settings,
        )