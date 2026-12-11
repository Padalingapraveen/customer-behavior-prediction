
"""Unit tests for reproducible LIME and PDP metadata."""

import hashlib
import json

from dataclasses import replace
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit
from sklearn.pipeline import Pipeline

from src.explainability import explanation_metadata as metadata

from src.explainability.explanation_persistence import (
    get_explanation_paths,
)

from src.explainability.shap_dataset import ShapPreparedData
from src.explainability.shap_engine import ShapExplanationResult

from src.explainability.lime_dataset import prepare_lime_data

from src.explainability.lime_engine import (
    LimeSettings,
    LimeCustomerExplanation,
    LimeFeatureContribution,
)

from src.explainability.lime_comparison import (
    compare_all_customers,
)

from src.explainability.pdp_engine import (
    PDPSettings,
    PDPFeatureResult,
)


class DummyClassifier:
    """Provide deterministic synthetic churn probabilities."""

    classes_ = np.array([0, 1])

    def predict_proba(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """Calculate deterministic binary probabilities."""

        scores = (
            0.015 * frame["numeric__recency_days"].to_numpy()
            - 0.035
            * frame["numeric__engagement_score"].to_numpy()
        )

        probabilities = expit(scores)

        return np.column_stack(
            (1 - probabilities, probabilities)
        )


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Create aligned synthetic metadata inputs."""

    names = (
        "numeric__recency_days",
        "numeric__engagement_score",
        "country__country_United Kingdom",
        "country__country_France",
    )

    customer_ids = (101, 102, 103)

    features = pd.DataFrame(
        [
            [10.0, 95.0, 1.0, 0.0],
            [550.0, 5.0, 1.0, 0.0],
            [100.0, 43.0, 0.0, 1.0],
        ],
        columns=names,
    )

    classifier = DummyClassifier()

    probabilities = classifier.predict_proba(
        features
    )[:, 1]

    raw_scores = (
        0.015 * features[names[0]].to_numpy()
        - 0.035 * features[names[1]].to_numpy()
    )

    values = np.column_stack(
        (
            0.015 * features[names[0]].to_numpy(),
            -0.035 * features[names[1]].to_numpy(),
            np.zeros(3),
            np.zeros(3),
        )
    )

    model_path = tmp_path / "lightgbm_test.joblib"

    model_path.write_bytes(
        b"synthetic metadata test artifact"
    )

    monkeypatch.setattr(
        metadata,
        "get_project_path",
        lambda _: tmp_path,
    )

    shap_data = ShapPreparedData(
        pipeline=Pipeline([]),
        classifier=classifier,
        selection={
            "model_name": "lightgbm",
            "experiment_id": "metadata-test",
            "selection_status": "provisional",
            "artifact_path": model_path.name,
            "validation_customers": 3,
            "threshold": 0.5,
        },
        customer_ids=customer_ids,
        original_features=features.copy(),
        transformed_features=features.copy(),
        feature_names=names,
        model_feature_names=names,
        probabilities=probabilities.copy(),
        raw_scores=raw_scores.copy(),
        predictions=(
            probabilities >= 0.5
        ).astype(np.int64),
        threshold=0.5,
    )

    shap_result = ShapExplanationResult(
        customer_ids=customer_ids,
        feature_names=names,
        values=values,
        base_values=np.zeros(3),
        feature_values=features.to_numpy(
            dtype=np.float64
        ),
        raw_scores=raw_scores.copy(),
        probabilities=probabilities.copy(),
        reconstructed_raw_scores=raw_scores.copy(),
        reconstructed_probabilities=probabilities.copy(),
        max_additivity_error=0.0,
        max_probability_error=0.0,
    )

    training = pd.DataFrame(
        [
            [20.0, 80.0, 1.0, 0.0],
            [150.0, 40.0, 0.0, 1.0],
            [300.0, 20.0, 1.0, 0.0],
            [90.0, 60.0, 0.0, 0.0],
        ],
        columns=names,
    )

    lime_data = prepare_lime_data(
        shap_data=shap_data,
        transformed_train=training,
        training_customer_ids=(
            1001, 1002, 1003, 1004
        ),
    )

    lime_settings = LimeSettings(
        random_seed=42,
        positive_class=1,
        num_samples=500,
        num_features=2,
        discretize_continuous=True,
        discretizer="quartile",
        sample_around_instance=True,
    )

    monkeypatch.setattr(
        metadata,
        "get_lime_settings",
        lambda _: lime_settings,
    )

    representatives = (
        ("low_risk", 101),
        ("high_risk", 102),
        ("borderline", 103),
    )

    local_predictions = (
        0.10,
        0.90,
        0.55,
    )

    fidelities = (
        0.70,
        0.50,
        -0.10,
    )

    lime_results = []

    for index, (risk_type, customer_id) in enumerate(
        representatives
    ):

        probability = float(probabilities[index])

        local_prediction = local_predictions[index]

        predicted_class = int(probability >= 0.5)

        local_class = int(local_prediction >= 0.5)

        contributions = (
            LimeFeatureContribution(
                rank=1,
                feature_index=0,
                feature_name=names[0],
                feature_value=float(
                    features.iloc[index, 0]
                ),
                rule="synthetic recency rule",
                weight=0.20,
                direction="increases_churn_score",
            ),
            LimeFeatureContribution(
                rank=2,
                feature_index=1,
                feature_name=names[1],
                feature_value=float(
                    features.iloc[index, 1]
                ),
                rule="synthetic engagement rule",
                weight=-0.10,
                direction="decreases_churn_score",
            ),
        )

        intercept = local_prediction - sum(
            item.weight for item in contributions
        )

        lime_results.append(
            LimeCustomerExplanation(
                customer_id=customer_id,
                risk_type=risk_type,
                row_index=index,
                churn_probability=probability,
                predicted_class=predicted_class,
                threshold=0.5,
                local_prediction=local_prediction,
                local_predicted_class=local_class,
                classification_agreement=(
                    predicted_class == local_class
                ),
                intercept=intercept,
                fidelity_r2=fidelities[index],
                approximation_error=abs(
                    probability - local_prediction
                ),
                reconstruction_error=0.0,
                num_samples=500,
                contributions=contributions,
            )
        )

    lime_results = tuple(lime_results)

    comparisons = compare_all_customers(
        shap_result,
        lime_results,
        lime_data.schema,
        lime_settings.num_features,
    )

    pdp_settings = PDPSettings(
        evaluation_partition="validation",
        positive_class=1,
        method="brute",
        grid_resolution=5,
        percentiles=(0.05, 0.95),
        features=(
            names[1],
            names[0],
        ),
    )

    monkeypatch.setattr(
        metadata,
        "get_pdp_settings",
        lambda: pdp_settings,
    )

    baseline = float(probabilities.mean())

    pdp_results = (
        PDPFeatureResult(
            feature=names[1],
            grid_values=np.array(
                [10.0, 50.0, 90.0]
            ),
            probabilities=np.array(
                [0.8, 0.5, 0.2]
            ),
            manual_probabilities=np.array(
                [0.8, 0.5, 0.2]
            ),
            baseline_probability=baseline,
            customer_count=3,
        ),
        PDPFeatureResult(
            feature=names[0],
            grid_values=np.array(
                [10.0, 100.0, 500.0]
            ),
            probabilities=np.array(
                [0.2, 0.5, 0.8]
            ),
            manual_probabilities=np.array(
                [0.2, 0.5, 0.8]
            ),
            baseline_probability=baseline,
            customer_count=3,
        ),
    )

    paths = get_explanation_paths(
        tmp_path / "output"
    )

    return {
        "shap_data": shap_data,
        "shap_result": shap_result,
        "lime_data": lime_data,
        "lime_settings": lime_settings,
        "lime_results": lime_results,
        "comparisons": comparisons,
        "pdp_settings": pdp_settings,
        "pdp_results": pdp_results,
        "paths": paths,
        "model_path": model_path,
    }


def build_lime(inputs, **overrides):
    """Build LIME metadata with optional test overrides."""

    arguments = {
        "data": inputs["lime_data"],
        "shap_result": inputs["shap_result"],
        "results": inputs["lime_results"],
        "comparisons": inputs["comparisons"],
        "settings": inputs["lime_settings"],
        "paths": inputs["paths"],
    }

    arguments.update(overrides)

    return metadata.build_lime_metadata(
        **arguments
    )


def build_pdp(inputs, **overrides):
    """Build PDP metadata with optional test overrides."""

    arguments = {
        "data": inputs["shap_data"],
        "results": inputs["pdp_results"],
        "settings": inputs["pdp_settings"],
        "paths": inputs["paths"],
    }

    arguments.update(overrides)

    return metadata.build_pdp_metadata(
        **arguments
    )


def validate_lime(inputs, **overrides):
    """Validate LIME metadata inputs."""

    arguments = {
        "data": inputs["lime_data"],
        "shap_result": inputs["shap_result"],
        "results": inputs["lime_results"],
        "comparisons": inputs["comparisons"],
        "settings": inputs["lime_settings"],
    }

    arguments.update(overrides)

    metadata.validate_lime_metadata_inputs(
        **arguments
    )


# ==========================================================
# STRICT JSON VALIDATION
# ==========================================================


def test_valid_metadata():
    payload = {
        "schema_version": "1.0.0",
        "probability": 0.42,
        "verified": True,
        "optional": None,
        "features": ["recency", "engagement"],
    }

    assert metadata.validate_metadata(
        payload
    ) == payload


def test_metadata_independent_copy():
    payload = {
        "nested": {"value": 1}
    }

    restored = metadata.validate_metadata(payload)

    restored["nested"]["value"] = 2

    assert payload["nested"]["value"] == 1


def test_metadata_tuple_conversion():
    assert metadata.validate_metadata(
        {"features": ("a", "b")}
    ) == {
        "features": ["a", "b"]
    }


@pytest.mark.parametrize(
    "payload",
    [
        {},
        None,
        [],
        "invalid",
        123,
    ],
)
def test_invalid_metadata(payload):
    with pytest.raises(
        ValueError,
        match="nonempty dictionary",
    ):
        metadata.validate_metadata(payload)


@pytest.mark.parametrize(
    "value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_nonfinite_metadata(value):
    with pytest.raises(ValueError):
        metadata.validate_metadata(
            {"value": value}
        )


def test_unsupported_metadata_object():
    with pytest.raises(TypeError):
        metadata.validate_metadata(
            {"value": object()}
        )


def test_dependency_versions():
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
    )

    result = metadata.get_dependency_versions(
        packages
    )

    assert set(result) == set(packages)

    for package in packages:
        assert result[package] == version(package)


def test_empty_dependency_collection():
    assert metadata.get_dependency_versions(
        ()
    ) == {}


# ==========================================================
# MODEL METADATA
# ==========================================================


def test_model_metadata(inputs):
    result = metadata.build_model_metadata(
        inputs["shap_data"]
    )

    assert result["model_name"] == "lightgbm"

    assert result["experiment_id"] == (
        "metadata-test"
    )

    assert result["selection_status"] == (
        "provisional"
    )

    assert result["artifact_path"] == (
        "lightgbm_test.joblib"
    )


def test_model_sha256(inputs):
    expected = hashlib.sha256(
        inputs["model_path"].read_bytes()
    ).hexdigest()

    result = metadata.build_model_metadata(
        inputs["shap_data"]
    )

    assert result["artifact_sha256"] == expected

    assert len(expected) == 64


def test_model_metadata_deterministic(inputs):
    first = metadata.build_model_metadata(
        inputs["shap_data"]
    )

    second = metadata.build_model_metadata(
        inputs["shap_data"]
    )

    assert first == second


def test_invalid_model_data_type():
    with pytest.raises(
        TypeError,
        match="Expected ShapPreparedData",
    ):
        metadata.build_model_metadata(None)


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "model_name",
            "random_forest",
            "Unexpected selected model",
        ),
        (
            "selection_status",
            "final",
            "Unexpected model selection status",
        ),
        (
            "validation_customers",
            999,
            "Validation customer count mismatch",
        ),
        (
            "threshold",
            0.7,
            "Classification threshold mismatch",
        ),
        (
            "experiment_id",
            "",
            "Invalid experiment identifier",
        ),
        (
            "experiment_id",
            "   ",
            "Invalid experiment identifier",
        ),
        (
            "experiment_id",
            123,
            "Invalid experiment identifier",
        ),
        (
            "artifact_path",
            "",
            "Invalid model artifact filename",
        ),
        (
            "artifact_path",
            "../model.joblib",
            "Invalid model artifact filename",
        ),
        (
            "artifact_path",
            "folder\\model.joblib",
            "Invalid model artifact filename",
        ),
        (
            "artifact_path",
            "B:model.joblib",
            "Invalid model artifact filename",
        ),
        (
            "artifact_path",
            "model.txt",
            "Invalid model artifact filename",
        ),
        (
            "artifact_path",
            None,
            "Invalid model artifact filename",
        ),
    ],
)
def test_invalid_model_selection(
    inputs,
    field,
    value,
    message,
):
    data = inputs["shap_data"]

    selection = {
        **data.selection,
        field: value,
    }

    invalid = replace(
        data,
        selection=selection,
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        metadata.build_model_metadata(invalid)


@pytest.mark.parametrize(
    "threshold",
    [0.0, 1.0, -0.1, 1.1],
)
def test_invalid_threshold(inputs, threshold):
    data = inputs["shap_data"]

    invalid = replace(
        data,
        threshold=threshold,
        selection={
            **data.selection,
            "threshold": threshold,
        },
    )

    with pytest.raises(
        ValueError,
        match="Invalid classification threshold",
    ):
        metadata.build_model_metadata(invalid)


@pytest.mark.parametrize(
    "threshold",
    [np.inf, -np.inf],
)
def test_nonfinite_threshold(inputs, threshold):
    data = inputs["shap_data"]

    invalid = replace(
        data,
        threshold=threshold,
        selection={
            **data.selection,
            "threshold": threshold,
        },
    )

    with pytest.raises(
        ValueError,
        match="Non-finite classification threshold",
    ):
        metadata.build_model_metadata(invalid)


def test_missing_model_artifact(inputs):
    data = inputs["shap_data"]

    invalid = replace(
        data,
        selection={
            **data.selection,
            "artifact_path": "missing.joblib",
        },
    )

    with pytest.raises(FileNotFoundError):
        metadata.build_model_metadata(invalid)


# ==========================================================
# SHAP ALIGNMENT
# ==========================================================


def test_valid_shap_alignment(inputs):
    metadata.validate_shap_alignment(
        inputs["shap_data"],
        inputs["shap_result"],
    )


def test_invalid_shap_result_type(inputs):
    with pytest.raises(
        TypeError,
        match="Expected ShapExplanationResult",
    ):
        metadata.validate_shap_alignment(
            inputs["shap_data"],
            None,
        )


@pytest.mark.parametrize(
    "field,message",
    [
        (
            "customer_ids",
            "SHAP customer alignment mismatch",
        ),
        (
            "feature_names",
            "SHAP feature alignment mismatch",
        ),
        (
            "probabilities",
            "SHAP probability alignment mismatch",
        ),
        (
            "raw_scores",
            "SHAP raw-score alignment mismatch",
        ),
        (
            "feature_values",
            "SHAP feature value alignment mismatch",
        ),
    ],
)
def test_invalid_shap_alignment(
    inputs,
    field,
    message,
):
    result = inputs["shap_result"]

    original = getattr(result, field)

    if isinstance(original, tuple):
        changed = tuple(reversed(original))
    else:
        changed = original + 0.01

    invalid = replace(
        result,
        **{field: changed},
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        metadata.validate_shap_alignment(
            inputs["shap_data"],
            invalid,
        )


# ==========================================================
# LIME METADATA VALIDATION
# ==========================================================


def test_valid_lime_inputs(inputs):
    validate_lime(inputs)


def test_invalid_lime_data_type(inputs):
    with pytest.raises(
        TypeError,
        match="Expected LimePreparedData",
    ):
        validate_lime(
            inputs,
            data=None,
        )


def test_lime_configuration_mismatch(inputs):
    settings = replace(
        inputs["lime_settings"],
        num_samples=1000,
    )

    with pytest.raises(
        ValueError,
        match="LIME configuration mismatch",
    ):
        validate_lime(
            inputs,
            settings=settings,
        )


def test_lime_schema_mismatch(inputs):
    data = inputs["lime_data"]

    schema = replace(
        data.schema,
        feature_names=tuple(
            reversed(data.schema.feature_names)
        ),
    )

    invalid = replace(
        data,
        schema=schema,
    )

    with pytest.raises(
        ValueError,
        match="LIME feature schema mismatch",
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


def test_insufficient_training_data(inputs):
    invalid = replace(
        inputs["lime_data"],
        training_customer_ids=(1001,),
    )

    with pytest.raises(
        ValueError,
        match="Insufficient explanation data",
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


def test_training_shape_mismatch(inputs):
    data = inputs["lime_data"]

    invalid = replace(
        data,
        training_reference=(
            data.training_reference[:-1]
        ),
    )

    with pytest.raises(
        ValueError,
        match="Training reference shape mismatch",
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


def test_validation_shape_mismatch(inputs):
    data = inputs["lime_data"]

    invalid = replace(
        data,
        validation_features=(
            data.validation_features[:-1]
        ),
    )

    with pytest.raises(
        ValueError,
        match="Validation feature shape mismatch",
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


@pytest.mark.parametrize(
    "field,message",
    [
        (
            "training_reference",
            "Non-finite training reference",
        ),
        (
            "validation_features",
            "Non-finite validation features",
        ),
    ],
)
@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_lime_data(
    inputs,
    field,
    message,
    value,
):
    data = inputs["lime_data"]

    changed = getattr(data, field).copy()

    changed[0, 0] = value

    invalid = replace(
        data,
        **{field: changed},
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


def test_duplicate_training_customers(inputs):
    invalid = replace(
        inputs["lime_data"],
        training_customer_ids=(
            1001, 1001, 1003, 1004
        ),
    )

    with pytest.raises(
        ValueError,
        match="Duplicate training customers",
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


def test_training_validation_overlap(inputs):
    invalid = replace(
        inputs["lime_data"],
        training_customer_ids=(
            101, 1002, 1003, 1004
        ),
    )

    with pytest.raises(
        ValueError,
        match="Training and validation overlap",
    ):
        validate_lime(
            inputs,
            data=invalid,
        )


def test_representative_order_mismatch(inputs):
    results = tuple(
        reversed(inputs["lime_results"])
    )

    with pytest.raises(
        ValueError,
        match="Representative customer mismatch",
    ):
        validate_lime(
            inputs,
            results=results,
        )


def test_missing_representative(inputs):
    with pytest.raises(
        ValueError,
        match="Representative customer mismatch",
    ):
        validate_lime(
            inputs,
            results=inputs["lime_results"][:-1],
        )


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "threshold",
            0.6,
            "LIME threshold mismatch",
        ),
        (
            "num_samples",
            999,
            "LIME sample count mismatch",
        ),
        (
            "contributions",
            (),
            "LIME contribution count mismatch",
        ),
        (
            "fidelity_r2",
            1.5,
            "Invalid LIME fidelity",
        ),
        (
            "reconstruction_error",
            -0.1,
            "Invalid reconstruction error",
        ),
        (
            "reconstruction_error",
            0.01,
            "Invalid reconstruction error",
        ),
        (
            "approximation_error",
            0.99,
            "Approximation error mismatch",
        ),
        (
            "intercept",
            0.99,
            "Local reconstruction mismatch",
        ),
        (
            "predicted_class",
            1,
            "Model classification mismatch",
        ),
        (
            "local_predicted_class",
            1,
            "Surrogate classification mismatch",
        ),
        (
            "classification_agreement",
            False,
            "Classification agreement mismatch",
        ),
    ],
)
def test_invalid_lime_result(
    inputs,
    field,
    value,
    message,
):
    results = inputs["lime_results"]

    invalid = replace(
        results[0],
        **{field: value},
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        validate_lime(
            inputs,
            results=(invalid, *results[1:]),
        )


@pytest.mark.parametrize(
    "field",
    [
        "churn_probability",
        "local_prediction",
        "intercept",
        "fidelity_r2",
        "approximation_error",
        "reconstruction_error",
    ],
)
@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_lime_metrics(
    inputs,
    field,
    value,
):
    results = inputs["lime_results"]

    invalid = replace(
        results[0],
        **{field: value},
    )

    with pytest.raises(
        ValueError,
        match="Non-finite LIME metrics",
    ):
        validate_lime(
            inputs,
            results=(invalid, *results[1:]),
        )


def test_comparison_mismatch(inputs):
    with pytest.raises(
        ValueError,
        match="SHAP-LIME comparison mismatch",
    ):
        validate_lime(
            inputs,
            comparisons=(),
        )


# ==========================================================
# COMPLETE LIME METADATA
# ==========================================================


def test_lime_metadata_structure(inputs):
    result = build_lime(inputs)

    assert result["schema_version"] == "1.0.0"

    assert result["model"]["model_name"] == (
        "lightgbm"
    )

    assert result["explanation"]["algorithm"] == (
        "LimeTabularExplainer"
    )

    assert len(
        result["representative_customers"]
    ) == 3

    assert len(result["artifacts"]) == 3


def test_lime_metadata_partitions(inputs):
    explanation = build_lime(inputs)[
        "explanation"
    ]

    assert explanation["reference_partition"] == (
        "train"
    )

    assert explanation["evaluation_partition"] == (
        "validation"
    )

    assert explanation["positive_class"] == 1


def test_lime_dataset_metadata(inputs):
    dataset = build_lime(inputs)["dataset"]

    assert dataset["training_customer_count"] == 4

    assert dataset["validation_customer_count"] == 3

    assert dataset["explained_customer_count"] == 3

    assert dataset["model_feature_count"] == 4

    assert dataset["compact_feature_count"] == 3

    assert dataset["numeric_feature_count"] == 2

    assert dataset["country_indicator_count"] == 2

    assert dataset["categorical_feature_index"] == 2

    assert dataset["training_unknown_country_count"] == 1

    assert dataset["validation_unknown_country_count"] == 0


def test_lime_verification_metadata(inputs):
    verification = build_lime(inputs)[
        "verification"
    ]

    assert verification[
        "training_validation_overlap_count"
    ] == 0

    assert verification[
        "validation_feature_roundtrip_verified"
    ] is True

    assert verification[
        "max_compact_probability_error"
    ] <= 1e-12

    assert verification[
        "max_local_reconstruction_error"
    ] == 0.0

    assert verification[
        "total_perturbation_samples"
    ] == 1500

    assert verification["model_retrained"] is False

    assert verification[
        "independent_test_evaluated"
    ] is False


def test_lime_summary_statistics(inputs):
    summary = build_lime(inputs)["summary"]

    results = inputs["lime_results"]

    assert summary["customer_count"] == 3

    assert summary["mean_fidelity_r2"] == (
        pytest.approx(
            np.mean([
                item.fidelity_r2
                for item in results
            ])
        )
    )

    assert summary["minimum_fidelity_r2"] == -0.10

    assert summary["maximum_fidelity_r2"] == 0.70

    assert summary["mean_approximation_error"] == (
        pytest.approx(
            np.mean([
                item.approximation_error
                for item in results
            ])
        )
    )

    assert summary["classification_agreement_count"] == 2

    assert summary["classification_disagreement_count"] == 1

    assert summary[
        "classification_disagreement_customers"
    ] == [103]


def test_lime_comparison_metadata(inputs):
    result = build_lime(inputs)["comparison"]

    assert result["shap_contribution_unit"] == (
        "log_odds"
    )

    assert result["lime_contribution_unit"] == (
        "local_probability_surrogate_weight"
    )

    assert result["top_k"] == 2

    assert result["summary"]["customer_count"] == 3


def test_lime_customer_summaries(inputs):
    customers = build_lime(inputs)[
        "representative_customers"
    ]

    assert [
        item["customer_id"]
        for item in customers
    ] == [101, 102, 103]

    for customer in customers:

        assert customer["contribution_count"] == 2

        assert "contributions" not in customer

        assert "features" not in customer["comparison"]

        assert customer[
            "surrogate_output_in_probability_range"
        ] is True


def test_lime_out_of_range_surrogate(inputs):
    results = inputs["lime_results"]

    original = results[0]

    changed = replace(
        original,
        local_prediction=-0.1,
        intercept=-0.1 - sum(
            item.weight
            for item in original.contributions
        ),
        approximation_error=abs(
            original.churn_probability + 0.1
        ),
    )

    updated = (
        changed,
        *results[1:],
    )

    comparisons = compare_all_customers(
        inputs["shap_result"],
        updated,
        inputs["lime_data"].schema,
        inputs["lime_settings"].num_features,
    )

    result = build_lime(
        inputs,
        results=updated,
        comparisons=comparisons,
    )

    assert result["summary"][
        "out_of_range_surrogate_count"
    ] == 1

    assert result["representative_customers"][0][
        "surrogate_output_in_probability_range"
    ] is False


def test_lime_artifact_names(inputs):
    artifacts = build_lime(inputs)["artifacts"]

    assert artifacts == {
        key: inputs["paths"][key].name
        for key in (
            "lime_explanations",
            "lime_comparison",
            "lime_metadata",
        )
    }


def test_lime_limitations(inputs):
    limitations = " ".join(
        build_lime(inputs)["limitations"]
    ).lower()

    assert "local approximation" in limitations

    assert "causal" in limitations

    assert "provisional" in limitations

    assert "independent test" in limitations

    assert "not directly comparable" in limitations


def test_lime_json_compatibility(inputs):
    result = build_lime(inputs)

    restored = json.loads(
        json.dumps(
            result,
            allow_nan=False,
        )
    )

    assert restored == result


def test_lime_metadata_determinism(inputs):
    assert build_lime(inputs) == build_lime(inputs)


def test_compact_probability_mismatch(
    inputs,
    monkeypatch,
):
    def incorrect_probabilities(self, features):
        return np.tile(
            [0.5, 0.5],
            (len(features), 1),
        )

    monkeypatch.setattr(
        type(inputs["lime_data"]),
        "predict_proba",
        incorrect_probabilities,
    )

    with pytest.raises(
        ValueError,
        match="Compact probability mismatch",
    ):
        build_lime(inputs)


# ==========================================================
# COMPLETE PDP METADATA
# ==========================================================


def test_pdp_metadata_structure(inputs):
    result = build_pdp(inputs)

    assert result["schema_version"] == "1.0.0"

    assert result["model"]["model_name"] == (
        "lightgbm"
    )

    assert result["explanation"]["algorithm"] == (
        "partial_dependence"
    )

    assert result["explanation"]["kind"] == (
        "average"
    )

    assert len(result["artifacts"]) == 3


def test_pdp_explanation_settings(inputs):
    explanation = build_pdp(inputs)[
        "explanation"
    ]

    assert explanation["evaluation_partition"] == (
        "validation"
    )

    assert explanation["method"] == "brute"

    assert explanation["grid_resolution"] == 5

    assert explanation["percentiles"] == [
        0.05, 0.95
    ]

    assert explanation["response_method"] == (
        "predict_proba"
    )

    assert explanation["feature_space"] == (
        "transformed_model_features"
    )


def test_pdp_dataset_metadata(inputs):
    dataset = build_pdp(inputs)["dataset"]

    assert dataset["customer_count"] == 3

    assert dataset["model_feature_count"] == 4

    assert dataset["selected_feature_count"] == 2

    assert dataset["selected_features"] == list(
        inputs["pdp_settings"].features
    )


def test_pdp_summary(inputs):
    summary = build_pdp(inputs)["summary"]

    assert summary["feature_count"] == 2

    assert summary["customer_count"] == 3

    assert summary["total_grid_points"] == 6

    assert summary["max_verification_error"] == 0

    assert summary["features"][0][
        "endpoint_change"
    ] == pytest.approx(-0.6)

    assert summary["features"][1][
        "endpoint_change"
    ] == pytest.approx(0.6)


def test_pdp_verification(inputs):
    verification = build_pdp(inputs)[
        "verification"
    ]

    assert verification["baseline_probability"] == (
        pytest.approx(
            inputs["shap_data"].probabilities.mean()
        )
    )

    assert verification[
        "manual_probability_comparison"
    ] is True

    assert verification[
        "max_verification_error"
    ] == 0

    assert verification["verification_atol"] == 1e-12

    assert verification["verification_rtol"] == 0.0

    assert verification["model_retrained"] is False

    assert verification[
        "independent_test_evaluated"
    ] is False


def test_pdp_artifact_names(inputs):
    artifacts = build_pdp(inputs)["artifacts"]

    assert artifacts == {
        key: inputs["paths"][key].name
        for key in (
            "pdp_values",
            "pdp_plot",
            "pdp_metadata",
        )
    }


def test_pdp_limitations(inputs):
    limitations = " ".join(
        build_pdp(inputs)["limitations"]
    ).lower()

    assert "causal" in limitations

    assert "correlated features" in limitations

    assert "derived feature" in limitations

    assert "provisional" in limitations

    assert "independent test" in limitations


def test_pdp_json_compatibility(inputs):
    result = build_pdp(inputs)

    assert json.loads(
        json.dumps(
            result,
            allow_nan=False,
        )
    ) == result


def test_pdp_metadata_determinism(inputs):
    assert build_pdp(inputs) == build_pdp(inputs)


def test_invalid_pdp_data_type(inputs):
    with pytest.raises(
        TypeError,
        match="Expected ShapPreparedData",
    ):
        build_pdp(
            inputs,
            data=None,
        )


def test_pdp_configuration_mismatch(inputs):
    settings = replace(
        inputs["pdp_settings"],
        grid_resolution=10,
    )

    with pytest.raises(
        ValueError,
        match="PDP configuration mismatch",
    ):
        build_pdp(
            inputs,
            settings=settings,
        )


def test_pdp_feature_order_mismatch(inputs):
    results = tuple(
        reversed(inputs["pdp_results"])
    )

    with pytest.raises(
        ValueError,
        match="PDP feature ordering mismatch",
    ):
        build_pdp(
            inputs,
            results=results,
        )


def test_pdp_customer_count_mismatch(inputs):
    results = tuple(
        replace(item, customer_count=99)
        for item in inputs["pdp_results"]
    )

    with pytest.raises(
        ValueError,
        match="PDP customer count mismatch",
    ):
        build_pdp(
            inputs,
            results=results,
        )


def test_pdp_baseline_mismatch(inputs):
    results = tuple(
        replace(
            item,
            baseline_probability=0.99,
        )
        for item in inputs["pdp_results"]
    )

    with pytest.raises(
        ValueError,
        match="PDP baseline mismatch",
    ):
        build_pdp(
            inputs,
            results=results,
        )


def test_pdp_grid_resolution_mismatch(inputs):
    original = inputs["pdp_results"]

    probabilities = np.linspace(
        0.8, 0.2, 6
    )

    invalid = replace(
        original[0],
        grid_values=np.linspace(
            10.0, 90.0, 6
        ),
        probabilities=probabilities,
        manual_probabilities=probabilities.copy(),
    )

    with pytest.raises(
        ValueError,
        match="PDP grid resolution mismatch",
    ):
        build_pdp(
            inputs,
            results=(
                invalid,
                original[1],
            ),
        )


def test_pdp_numerical_mismatch(inputs):
    original = inputs["pdp_results"]

    invalid = replace(
        original[0],
        manual_probabilities=(
            original[0].probabilities + 0.01
        ),
    )

    with pytest.raises(ValueError):
        build_pdp(
            inputs,
            results=(
                invalid,
                original[1],
            ),
        )


# ==========================================================
# CROSS-METADATA CONSISTENCY
# ==========================================================


def test_shared_model_identity(inputs):
    lime = build_lime(inputs)

    pdp = build_pdp(inputs)

    assert lime["model"] == pdp["model"]


def test_shared_prediction_date(inputs):
    lime = build_lime(inputs)

    pdp = build_pdp(inputs)

    assert lime["dataset"]["prediction_date"] == (
        pdp["dataset"]["prediction_date"]
    )


def test_shared_classification_threshold(inputs):
    lime = build_lime(inputs)

    pdp = build_pdp(inputs)

    assert lime["explanation"][
        "classification_threshold"
    ] == pdp["explanation"][
        "classification_threshold"
    ]


def test_shared_project_version(inputs):
    lime = build_lime(inputs)

    pdp = build_pdp(inputs)

    assert lime["project_version"] == (
        pdp["project_version"]
    )


def test_metadata_preserves_model_artifact(inputs):
    path = inputs["model_path"]

    original = path.read_bytes()

    build_lime(inputs)

    build_pdp(inputs)

    assert path.read_bytes() == original


def test_metadata_preserves_source_arrays(inputs):
    data = inputs["lime_data"]

    training = data.training_reference.copy()

    validation = data.validation_features.copy()

    shap_values = inputs[
        "shap_result"
    ].values.copy()

    build_lime(inputs)

    build_pdp(inputs)

    np.testing.assert_array_equal(
        data.training_reference,
        training,
    )

    np.testing.assert_array_equal(
        data.validation_features,
        validation,
    )

    np.testing.assert_array_equal(
        inputs["shap_result"].values,
        shap_values,
    )


def test_metadata_does_not_publish_artifacts(inputs):
    build_lime(inputs)

    build_pdp(inputs)

    assert all(
        not path.exists()
        for path in inputs["paths"].values()
    )
