"""Unit tests for reversible LIME feature preparation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.explainability.lime_dataset import (
    build_lime_schema,
    decode_compact_features,
    encode_compact_features,
    prepare_lime_data,
    verify_feature_roundtrip,
)


@pytest.fixture
def feature_names():
    """Return example transformed model feature names."""

    return (
        "numeric__recency_days",
        "numeric__historical_clv",
        "country__country_India",
        "country__country_United Kingdom",
    )


@pytest.fixture
def schema(feature_names):
    """Return a valid compact feature schema."""

    return build_lime_schema(feature_names)


@pytest.fixture
def frame(feature_names):
    """Return known and unknown country examples."""

    return pd.DataFrame(
        [
            [10.0, 500.0, 1.0, 0.0],
            [20.0, -50.0, 0.0, 1.0],
            [30.0, 0.0, 0.0, 0.0],
        ],
        columns=feature_names,
    )


class DummyClassifier:
    """Provide deterministic binary probabilities for unit tests."""

    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        """Return probabilities based on the first feature."""

        positive = np.clip(
            frame.iloc[:, 0].to_numpy() / 100,
            0,
            1,
        )

        return np.column_stack(
            (1 - positive, positive)
        )


def make_shap_data(frame):
    """Create minimal aligned SHAP data for unit tests."""

    classifier = DummyClassifier()

    return SimpleNamespace(
        feature_names=tuple(frame.columns),
        transformed_features=frame,
        customer_ids=(101, 102, 103),
        classifier=classifier,
        probabilities=classifier.predict_proba(frame)[:, 1],
    )


def test_schema_feature_count(schema):
    assert len(schema.feature_names) == 4
    assert len(schema.compact_feature_names) == 3


def test_country_index(schema):
    assert schema.country_index == 2


def test_country_names(schema):
    assert schema.country_names == (
        "Unknown country",
        "India",
        "United Kingdom",
    )


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("numeric__a", "numeric__a"),
        ("numeric__a",),
        ("country__country_India",),
        ("numeric__a", "unsupported"),
        ("numeric__a", "country__country_"),
        ("numeric__a", ""),
        ("numeric__a", None),
    ],
)
def test_invalid_schema(names):
    with pytest.raises(ValueError):
        build_lime_schema(names)


def test_encode_shape(frame, schema):
    result = encode_compact_features(frame, schema)
    assert result.shape == (3, 3)


def test_encode_country_codes(frame, schema):
    result = encode_compact_features(frame, schema)

    np.testing.assert_array_equal(
        result[:, -1],
        [1, 2, 0],
    )


def test_negative_values_preserved(frame, schema):
    result = encode_compact_features(frame, schema)
    assert result[1, 1] == -50.0


def test_encode_invalid_type(schema):
    with pytest.raises(TypeError):
        encode_compact_features([], schema)


def test_encode_empty_frame(frame, schema):
    with pytest.raises(ValueError):
        encode_compact_features(frame.iloc[:0], schema)


def test_encode_wrong_order(frame, schema):
    with pytest.raises(ValueError):
        encode_compact_features(
            frame.iloc[:, ::-1],
            schema,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_numeric(frame, schema, value):
    frame.iloc[0, 0] = value

    with pytest.raises(ValueError):
        encode_compact_features(frame, schema)


@pytest.mark.parametrize(
    "value",
    [-1.0, 0.5, 2.0, np.nan],
)
def test_nonbinary_country(frame, schema, value):
    frame.iloc[0, 2] = value

    with pytest.raises(ValueError):
        encode_compact_features(frame, schema)


def test_multiple_countries(frame, schema):
    frame.iloc[0, 3] = 1.0

    with pytest.raises(ValueError):
        encode_compact_features(frame, schema)


def test_decode_roundtrip(frame, schema):
    compact = encode_compact_features(frame, schema)

    restored = decode_compact_features(
        compact,
        schema,
    )

    pd.testing.assert_frame_equal(
        restored,
        frame,
    )


def test_unknown_country_roundtrip(frame, schema):
    compact = encode_compact_features(frame, schema)

    restored = decode_compact_features(
        compact,
        schema,
    )

    assert restored.iloc[2, 2:].sum() == 0


@pytest.mark.parametrize(
    "samples",
    [
        np.array([1, 2, 3]),
        np.empty((0, 3)),
        np.ones((2, 4)),
        np.array([[1, 2, np.nan]]),
        np.array([[1, 2, np.inf]]),
        np.array([[1, 2, 1.5]]),
        np.array([[1, 2, -1]]),
        np.array([[1, 2, 3]]),
    ],
)
def test_invalid_compact_matrix(samples, schema):
    with pytest.raises(ValueError):
        decode_compact_features(samples, schema)


def test_verify_roundtrip(frame, schema):
    compact = encode_compact_features(frame, schema)

    verify_feature_roundtrip(
        frame,
        compact,
        schema,
    )


def test_roundtrip_mismatch(frame, schema):
    compact = encode_compact_features(frame, schema)
    compact[0, 0] += 1

    with pytest.raises(ValueError):
        verify_feature_roundtrip(
            frame,
            compact,
            schema,
        )


def test_interleaved_feature_order(frame):
    reordered = frame.iloc[:, [2, 0, 3, 1]]

    schema = build_lime_schema(
        tuple(reordered.columns)
    )

    compact = encode_compact_features(
        reordered,
        schema,
    )

    restored = decode_compact_features(
        compact,
        schema,
    )

    pd.testing.assert_frame_equal(
        restored,
        reordered,
    )


def test_prepare_lime_data(frame):
    shap_data = make_shap_data(frame)

    result = prepare_lime_data(
        shap_data,
        frame.copy(),
        (201, 202, 203),
    )

    assert result.training_reference.shape == (3, 3)
    assert result.validation_features.shape == (3, 3)

    np.testing.assert_allclose(
        result.predict_proba(
            result.validation_features
        )[:, 1],
        shap_data.probabilities,
    )


@pytest.mark.parametrize(
    "customer_ids",
    [
        (201, 202),
        (201, 201, 203),
        (101, 202, 203),
    ],
)
def test_invalid_training_customers(
    frame,
    customer_ids,
):
    with pytest.raises(ValueError):
        prepare_lime_data(
            make_shap_data(frame),
            frame,
            customer_ids,
        )


def test_duplicate_validation_customers(frame):
    shap_data = make_shap_data(frame)
    shap_data.customer_ids = (101, 101, 103)

    with pytest.raises(ValueError):
        prepare_lime_data(
            shap_data,
            frame,
            (201, 202, 203),
        )


def test_validation_count_mismatch(frame):
    shap_data = make_shap_data(frame)
    shap_data.customer_ids = (101, 102)

    with pytest.raises(ValueError):
        prepare_lime_data(
            shap_data,
            frame,
            (201, 202, 203),
        )


def test_unexpected_classes(frame):
    shap_data = make_shap_data(frame)
    shap_data.classifier.classes_ = np.array([1, 0])

    with pytest.raises(ValueError):
        prepare_lime_data(
            shap_data,
            frame,
            (201, 202, 203),
        )


def test_prediction_mismatch(frame):
    shap_data = make_shap_data(frame)
    shap_data.probabilities = np.zeros(3)

    with pytest.raises(ValueError):
        prepare_lime_data(
            shap_data,
            frame,
            (201, 202, 203),
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        np.ones((3, 1)),
        np.full((3, 2), np.nan),
        np.tile([-0.1, 1.1], (3, 1)),
        np.tile([0.2, 0.3], (3, 1)),
    ],
)
def test_invalid_model_probabilities(
    frame,
    probabilities,
):
    shap_data = make_shap_data(frame)

    prepared = prepare_lime_data(
        shap_data,
        frame,
        (201, 202, 203),
    )

    prepared.shap_data.classifier.predict_proba = (
        lambda samples: probabilities
    )

    with pytest.raises(ValueError):
        prepared.predict_proba(
            prepared.validation_features
        )