"""Integration tests for actual LIME dataset preparation."""

import numpy as np
import pytest

from src.explainability.lime_dataset import (
    decode_compact_features,
    encode_compact_features,
    load_lime_prepared_data,
)
from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


@pytest.fixture(scope="module")
def prepared_data():
    """Load actual model data once and protect existing artifacts."""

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


def test_training_reference_shape(prepared_data):
    """Verify the actual training reference dimensions."""

    assert prepared_data.training_reference.shape == (
        3656,
        21,
    )


def test_validation_feature_shape(prepared_data):
    """Verify the actual validation dimensions."""

    assert prepared_data.validation_features.shape == (
        784,
        21,
    )


def test_original_feature_count(prepared_data):
    """Verify the original model feature count."""

    assert len(
        prepared_data.schema.feature_names
    ) == 60


def test_numeric_feature_count(prepared_data):
    """Verify the numerical feature count."""

    assert len(
        prepared_data.schema.numeric_features
    ) == 20


def test_country_feature_count(prepared_data):
    """Verify the original country indicator count."""

    assert len(
        prepared_data.schema.country_features
    ) == 40


def test_compact_feature_order(prepared_data):
    """Verify compact feature names and categorical position."""

    schema = prepared_data.schema

    assert schema.compact_feature_names == (
        schema.numeric_features + ("country",)
    )

    assert schema.country_index == 20


def test_country_label_count(prepared_data):
    """Verify known country labels and unknown-country support."""

    names = prepared_data.schema.country_names

    assert len(names) == 41
    assert names[0] == "Unknown country"
    assert len(set(names)) == len(names)


def test_customer_partition_integrity(prepared_data):
    """Ensure training and validation customers are disjoint."""

    train_ids = prepared_data.training_customer_ids

    validation_ids = (
        prepared_data.shap_data.customer_ids
    )

    assert len(train_ids) == 3656
    assert len(validation_ids) == 784

    assert len(set(train_ids)) == len(train_ids)

    assert len(set(validation_ids)) == len(
        validation_ids
    )

    assert set(train_ids).isdisjoint(
        validation_ids
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "training_reference",
        "validation_features",
    ],
)
def test_finite_compact_features(
    prepared_data,
    attribute,
):
    """Reject missing or non-finite feature values."""

    matrix = getattr(
        prepared_data,
        attribute,
    )

    assert np.isfinite(matrix).all()


@pytest.mark.parametrize(
    "attribute,expected_rows",
    [
        ("training_reference", 3656),
        ("validation_features", 784),
    ],
)
def test_reconstructed_dimensions(
    prepared_data,
    attribute,
    expected_rows,
):
    """Verify reconstructed model input dimensions."""

    restored = decode_compact_features(
        getattr(prepared_data, attribute),
        prepared_data.schema,
    )

    assert restored.shape == (
        expected_rows,
        60,
    )

    assert tuple(restored.columns) == (
        prepared_data.schema.feature_names
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "training_reference",
        "validation_features",
    ],
)
def test_compact_roundtrip(
    prepared_data,
    attribute,
):
    """Verify reversible compact encoding."""

    original = getattr(
        prepared_data,
        attribute,
    )

    restored = decode_compact_features(
        original,
        prepared_data.schema,
    )

    encoded = encode_compact_features(
        restored,
        prepared_data.schema,
    )

    np.testing.assert_array_equal(
        original,
        encoded,
    )


def test_exact_validation_reconstruction(
    prepared_data,
):
    """Verify exact reconstruction of actual validation features."""

    restored = decode_compact_features(
        prepared_data.validation_features,
        prepared_data.schema,
    )

    original = (
        prepared_data.shap_data.transformed_features
    )

    assert tuple(restored.columns) == tuple(
        original.columns
    )

    np.testing.assert_array_equal(
        restored.to_numpy(),
        original.to_numpy(),
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "training_reference",
        "validation_features",
    ],
)
def test_country_encoding_integrity(
    prepared_data,
    attribute,
):
    """Ensure actual customers have valid country indicators."""

    restored = decode_compact_features(
        getattr(prepared_data, attribute),
        prepared_data.schema,
    )

    countries = restored[
        list(prepared_data.schema.country_features)
    ].to_numpy()

    assert np.isin(
        countries,
        [0.0, 1.0],
    ).all()

    np.testing.assert_array_equal(
        countries.sum(axis=1),
        np.ones(len(restored)),
    )


def test_unknown_country_support(prepared_data):
    """Verify unseen countries reconstruct to all-zero indicators."""

    sample = (
        prepared_data.validation_features[:1].copy()
    )

    sample[
        0,
        prepared_data.schema.country_index,
    ] = 0

    restored = decode_compact_features(
        sample,
        prepared_data.schema,
    )

    countries = restored[
        list(prepared_data.schema.country_features)
    ].to_numpy()

    assert countries.sum() == 0

    probabilities = prepared_data.predict_proba(
        sample
    )

    assert probabilities.shape == (1, 2)

    assert np.isfinite(probabilities).all()


def test_probability_output_shape(prepared_data):
    """Verify binary probability output dimensions and validity."""

    probabilities = prepared_data.predict_proba(
        prepared_data.validation_features
    )

    assert probabilities.shape == (784, 2)

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-12,
        rtol=0,
    )


def test_validation_prediction_equivalence(
    prepared_data,
):
    """Verify all original validation probabilities are preserved."""

    probabilities = prepared_data.predict_proba(
        prepared_data.validation_features
    )

    np.testing.assert_allclose(
        probabilities[:, 1],
        prepared_data.shap_data.probabilities,
        atol=1e-12,
        rtol=0,
    )


def test_validation_classification_equivalence(
    prepared_data,
):
    """Verify classification decisions remain unchanged."""

    probabilities = prepared_data.predict_proba(
        prepared_data.validation_features
    )[:, 1]

    threshold = prepared_data.shap_data.threshold

    predictions = (
        probabilities >= threshold
    ).astype(int)

    expected = (
        prepared_data.shap_data.probabilities
        >= threshold
    ).astype(int)

    np.testing.assert_array_equal(
        predictions,
        expected,
    )


@pytest.mark.parametrize(
    "customer_id,expected_probability",
    [
        (13408, 0.11140548565431138),
        (14637, 0.9004781033761237),
        (16305, 0.4975657713049483),
    ],
)
def test_representative_customer_predictions(
    prepared_data,
    customer_id,
    expected_probability,
):
    """Verify predictions for the official SHAP customers."""

    row = prepared_data.shap_data.customer_ids.index(
        customer_id
    )

    sample = prepared_data.validation_features[
        row:row + 1
    ]

    probability = prepared_data.predict_proba(
        sample
    )[0, 1]

    assert probability == pytest.approx(
        expected_probability,
        abs=1e-12,
        rel=0,
    )

    country_code = int(
        sample[
            0,
            prepared_data.schema.country_index,
        ]
    )

    assert (
        prepared_data.schema.country_names[
            country_code
        ]
        == "United Kingdom"
    )


def test_classifier_classes(prepared_data):
    """Verify retained and churn class ordering."""

    np.testing.assert_array_equal(
        prepared_data.shap_data.classifier.classes_,
        [0, 1],
    )


def test_classification_threshold(prepared_data):
    """Verify the existing classification threshold."""

    assert prepared_data.shap_data.threshold == 0.5