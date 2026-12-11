"""Integration tests for actual customer business explanations."""

import json

import numpy as np
import pytest

from src.explainability.business_explanations import (
    build_business_explanations,
    build_customer_business_explanation,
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

EXPECTED_PROBABILITIES = {
    13408: 0.11140548565431138,
    14637: 0.9004781033761237,
    16305: 0.4975657713049483,
}

EXPECTED_CLASSES = {
    13408: 0,
    14637: 1,
    16305: 0,
}

EXPECTED_DOMINANT_FEATURES = {
    13408: "numeric__engagement_score",
    14637: "numeric__engagement_score",
    16305: "numeric__recency_days",
}

EXPECTED_TOP_FEATURES = {
    13408: (
        "numeric__engagement_score",
        "numeric__recency_days",
        "numeric__frequency",
    ),
    14637: (
        "numeric__engagement_score",
        "numeric__recency_days",
        "numeric__historical_clv",
    ),
    16305: (
        "numeric__recency_days",
        "numeric__engagement_score",
        "numeric__purchase_frequency_trend",
    ),
}


@pytest.fixture(scope="module")
def actual_explanations() -> dict:
    """Generate actual explanations while protecting existing artifacts."""

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    try:
        data = load_lime_prepared_data()

        shap_result = calculate_shap_explanations(
            data.shap_data
        )

        settings = get_lime_settings(
            len(data.schema.compact_feature_names)
        )

        lime_results = explain_lime_customers(
            data=data,
            representatives=REPRESENTATIVES,
            settings=settings,
        )

        original_values = shap_result.values.copy()

        original_features = (
            shap_result.feature_values.copy()
        )

        original_probabilities = (
            shap_result.probabilities.copy()
        )

        output = build_business_explanations(
            result=shap_result,
            threshold=data.shap_data.threshold,
            lime_explanations=lime_results,
        )

        yield {
            "data": data,
            "shap_result": shap_result,
            "lime_results": lime_results,
            "output": output,
            "original_values": original_values,
            "original_features": original_features,
            "original_probabilities": original_probabilities,
            "protected_paths": protected_paths,
            "protected_hashes": protected_hashes,
        }

    finally:
        verify_file_integrity(protected_hashes)

        assert set(
            get_shap_protected_paths()
        ) == set(protected_paths)


@pytest.fixture(scope="module")
def customer_records(
    actual_explanations: dict,
) -> dict:
    """Index generated business explanations by customer ID."""

    return {
        record["customer_id"]: record
        for record in actual_explanations[
            "output"
        ]["customers"]
    }


def test_actual_validation_dimensions(
    actual_explanations: dict,
) -> None:
    """Verify the existing validation explanation dimensions."""

    result = actual_explanations["shap_result"]

    assert result.values.shape == (784, 60)

    assert len(result.customer_ids) == 784

    assert len(result.feature_names) == 60


def test_actual_business_schema(
    actual_explanations: dict,
) -> None:
    """Verify the complete business output schema."""

    output = actual_explanations["output"]

    assert output["schema_version"] == "1.0.0"

    assert output["evaluation_partition"] == "validation"

    assert output["generation_method"] == (
        "deterministic_templates"
    )

    assert output["customer_count"] == 3

    assert output["max_factors"] == 3

    assert len(output["customers"]) == 3


def test_actual_representative_order(
    actual_explanations: dict,
) -> None:
    """Verify representative identity and ordering."""

    actual = tuple(
        (
            record["risk_type"],
            record["customer_id"],
        )
        for record in actual_explanations[
            "output"
        ]["customers"]
    )

    assert actual == REPRESENTATIVES


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_model_probabilities(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Preserve the original model probability."""

    record = customer_records[customer_id]

    assert record["churn_probability"] == pytest.approx(
        EXPECTED_PROBABILITIES[customer_id],
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_model_classification(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Preserve the original model decision."""

    record = customer_records[customer_id]

    assert record["predicted_class"] == (
        EXPECTED_CLASSES[customer_id]
    )

    assert record["classification_threshold"] == 0.5

    assert record["prediction_horizon_days"] == 90

    assert record["predicted_class"] == int(
        record["churn_probability"] >= 0.5
    )


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_dominant_features(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify the strongest actual SHAP contribution."""

    record = customer_records[customer_id]

    assert record["factor_count"] == 3

    assert record["primary_explanation_method"] == "SHAP"

    assert record["factors"][0]["feature_name"] == (
        EXPECTED_DOMINANT_FEATURES[customer_id]
    )


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_top_three_features(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify the previously established top-three features."""

    factors = customer_records[customer_id]["factors"]

    names = tuple(
        factor["feature_name"]
        for factor in factors
    )

    assert names == EXPECTED_TOP_FEATURES[customer_id]


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_factor_ranking(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify ranking and nonzero contribution selection."""

    factors = customer_records[customer_id]["factors"]

    assert [
        factor["rank"]
        for factor in factors
    ] == [1, 2, 3]

    magnitudes = [
        abs(factor["shap_value"])
        for factor in factors
    ]

    assert magnitudes == sorted(
        magnitudes,
        reverse=True,
    )

    assert all(
        magnitude > 0
        for magnitude in magnitudes
    )


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_factor_values(
    actual_explanations: dict,
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify feature values and SHAP contributions against the source."""

    result = actual_explanations["shap_result"]

    row_index = result.customer_ids.index(
        customer_id
    )

    factors = customer_records[customer_id]["factors"]

    for factor in factors:

        column_index = result.feature_names.index(
            factor["feature_name"]
        )

        assert factor["feature_value"] == pytest.approx(
            result.feature_values[
                row_index,
                column_index,
            ],
            abs=1e-12,
            rel=0,
        )

        assert factor["shap_value"] == pytest.approx(
            result.values[
                row_index,
                column_index,
            ],
            abs=1e-12,
            rel=0,
        )

        assert factor["contribution_unit"] == "log_odds"


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_factor_direction(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify business wording against actual contribution signs."""

    factors = customer_records[customer_id]["factors"]

    for factor in factors:

        description = factor["description"]

        if factor["shap_value"] > 0:

            assert factor["direction"] == "increases_risk"

            assert "increases" in description

        else:

            assert factor["direction"] == "decreases_risk"

            assert "reduces" in description

        assert "model's predicted churn risk" in description


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_lime_evidence(
    actual_explanations: dict,
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify complementary evidence against actual LIME results."""

    lime_by_customer = {
        explanation.customer_id: explanation
        for explanation in actual_explanations[
            "lime_results"
        ]
    }

    source = lime_by_customer[customer_id]

    evidence = customer_records[
        customer_id
    ]["complementary_evidence"]

    assert evidence["method"] == "LIME"

    assert evidence["local_prediction"] == pytest.approx(
        source.local_prediction,
        abs=1e-12,
        rel=0,
    )

    assert evidence["fidelity_r2"] == pytest.approx(
        source.fidelity_r2,
        abs=1e-12,
        rel=0,
    )

    assert evidence["approximation_error"] == pytest.approx(
        source.approximation_error,
        abs=1e-12,
        rel=0,
    )

    assert evidence["classification_agreement"] == (
        source.classification_agreement
    )


def test_actual_borderline_disagreement(
    customer_records: dict,
) -> None:
    """Preserve the model decision despite LIME disagreement."""

    record = customer_records[16305]

    evidence = record["complementary_evidence"]

    assert record["risk_type"] == "borderline"

    assert record["churn_probability"] < 0.5

    assert record["predicted_class"] == 0

    assert evidence["local_prediction"] >= 0.5

    assert evidence["classification_agreement"] is False

    assert "disagrees" in evidence["description"]

    assert "caution" in evidence["description"]

    assert "likely to be retained" in record[
        "business_summary"
    ]


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305],
)
def test_actual_business_summary(
    customer_records: dict,
    customer_id: int,
) -> None:
    """Verify readable and numerically consistent business summaries."""

    record = customer_records[customer_id]

    summary = record["business_summary"]

    probability = record["churn_probability"]

    assert f"{probability:.2%}" in summary

    assert "90 days" in summary

    assert "50.00%" in summary

    for factor in record["factors"]:

        assert factor["description"] in summary

    if record["predicted_class"] == 1:

        assert "likely to churn" in summary

    else:

        assert "likely to be retained" in summary


def test_actual_noncausal_limitation(
    customer_records: dict,
) -> None:
    """Ensure explanations do not claim causal conclusions."""

    for record in customer_records.values():

        assert "do not establish" in record["limitation"]

        assert "actual causes" in record["limitation"]


def test_actual_json_serialization(
    actual_explanations: dict,
) -> None:
    """Verify strict JSON compatibility."""

    output = actual_explanations["output"]

    serialized = json.dumps(
        output,
        allow_nan=False,
        sort_keys=True,
    )

    assert json.loads(serialized) == output


def test_actual_business_determinism(
    actual_explanations: dict,
) -> None:
    """Verify deterministic generation from identical evidence."""

    regenerated = build_business_explanations(
        result=actual_explanations["shap_result"],
        threshold=0.5,
        lime_explanations=actual_explanations[
            "lime_results"
        ],
    )

    assert regenerated == actual_explanations["output"]


def test_actual_lime_order_independence(
    actual_explanations: dict,
) -> None:
    """Verify customer-based alignment of complementary evidence."""

    regenerated = build_business_explanations(
        result=actual_explanations["shap_result"],
        threshold=0.5,
        lime_explanations=tuple(
            reversed(
                actual_explanations["lime_results"]
            )
        ),
    )

    assert regenerated == actual_explanations["output"]


def test_actual_single_customer_consistency(
    actual_explanations: dict,
    customer_records: dict,
) -> None:
    """Verify individual and batch explanation consistency."""

    for explanation in actual_explanations[
        "lime_results"
    ]:

        record = build_customer_business_explanation(
            result=actual_explanations["shap_result"],
            customer_id=explanation.customer_id,
            risk_type=explanation.risk_type,
            threshold=0.5,
            lime_explanation=explanation,
        )

        assert record == customer_records[
            explanation.customer_id
        ]


def test_actual_shap_data_preservation(
    actual_explanations: dict,
) -> None:
    """Ensure explanation generation does not mutate source arrays."""

    result = actual_explanations["shap_result"]

    np.testing.assert_array_equal(
        result.values,
        actual_explanations["original_values"],
    )

    np.testing.assert_array_equal(
        result.feature_values,
        actual_explanations["original_features"],
    )

    np.testing.assert_array_equal(
        result.probabilities,
        actual_explanations["original_probabilities"],
    )


def test_actual_protected_artifact_integrity(
    actual_explanations: dict,
) -> None:
    """Verify existing model and explanation artifact hashes."""

    protected_paths = actual_explanations["protected_paths"]
    protected_hashes = actual_explanations["protected_hashes"]

    assert len(protected_paths) >= 63
    assert len(protected_paths) == len(protected_hashes)
    assert {path.resolve() for path in protected_paths} == set(
        protected_hashes
    )

    verify_file_integrity(protected_hashes)


def test_actual_protected_artifact_inventory(
    actual_explanations: dict,
) -> None:
    """Verify that no protected artifacts were added or removed."""

    assert set(
        get_shap_protected_paths()
    ) == set(
        actual_explanations["protected_paths"]
    )
