"""Tests for LSTM sequence preprocessing."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.models.lstm_preprocessing import LSTMPreprocessor


@pytest.fixture
def training_sequences() -> dict[int, pd.DataFrame]:
    """Provide synthetic historical training sequences."""

    return {
        1: pd.DataFrame(
            {
                "customer_id": [1, 1, 1],
                "purchase_amount": [100.0, 200.0, 300.0],
                "purchase_gap_days": [0.0, 7.0, 12.0],
                "days_before_cutoff": [40.0, 33.0, 21.0],
                "category": [
                    "home_decor",
                    "kitchen_dining",
                    "seasonal",
                ],
            }
        ),
        2: pd.DataFrame(
            {
                "customer_id": [2, 2],
                "purchase_amount": [50.0, 150.0],
                "purchase_gap_days": [0.0, 10.0],
                "days_before_cutoff": [30.0, 20.0],
                "category": [
                    "garden_outdoor",
                    "other",
                ],
            }
        ),
    }


@pytest.fixture
def validation_sequences() -> dict[int, pd.DataFrame]:
    """Provide independent validation sequences."""

    return {
        3: pd.DataFrame(
            {
                "customer_id": [3, 3],
                "purchase_amount": [1000.0, 2000.0],
                "purchase_gap_days": [0.0, 15.0],
                "days_before_cutoff": [25.0, 10.0],
                "category": [
                    "toys_games",
                    "bags_accessories",
                ],
            }
        )
    }


@pytest.fixture
def fitted_preprocessor(
    training_sequences,
) -> LSTMPreprocessor:
    """Return a training-fitted preprocessor."""

    return LSTMPreprocessor().fit(training_sequences)


def test_input_dimension():
    assert LSTMPreprocessor().input_dim == 11


def test_feature_names():
    preprocessor = LSTMPreprocessor()

    assert len(preprocessor.feature_names) == 11

    assert preprocessor.feature_names[:3] == (
        "purchase_amount",
        "purchase_gap_days",
        "days_before_cutoff",
    )


def test_fit_statistics(fitted_preprocessor):
    assert fitted_preprocessor.training_customers_ == 2
    assert fitted_preprocessor.training_events_ == 5


def test_fit_returns_self(training_sequences):
    preprocessor = LSTMPreprocessor()

    assert preprocessor.fit(training_sequences) is preprocessor


def test_transform_dimensions(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    assert transformed[1].shape == (3, 11)
    assert transformed[2].shape == (2, 11)


def test_output_dtype(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    assert all(
        values.dtype == np.float32
        for values in transformed.values()
    )


def test_output_contiguous(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    assert all(
        values.flags.c_contiguous
        for values in transformed.values()
    )


def test_finite_outputs(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    assert all(
        np.isfinite(values).all()
        for values in transformed.values()
    )


def test_training_numeric_mean(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    combined = np.concatenate(
        list(transformed.values())
    )

    np.testing.assert_allclose(
        combined[:, :3].mean(axis=0),
        np.zeros(3),
        atol=1e-6,
    )


def test_training_numeric_standard_deviation(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    combined = np.concatenate(
        list(transformed.values())
    )

    np.testing.assert_allclose(
        combined[:, :3].std(axis=0),
        np.ones(3),
        atol=1e-6,
    )


def test_log_transformation(training_sequences):
    preprocessor = LSTMPreprocessor()

    numeric = preprocessor.extract_numeric(
        training_sequences[1]
    )

    assert numeric[0, 0] == pytest.approx(
        np.log1p(100.0)
    )

    assert numeric[0, 1] == 0.0


def test_one_hot_encoding(
    fitted_preprocessor,
    training_sequences,
):
    transformed = fitted_preprocessor.transform(
        training_sequences
    )

    for values in transformed.values():

        encoded = values[:, 3:]

        assert np.isin(encoded, [0, 1]).all()

        np.testing.assert_array_equal(
            encoded.sum(axis=1),
            np.ones(len(encoded)),
        )


def test_category_position(
    fitted_preprocessor,
    training_sequences,
):
    encoded = fitted_preprocessor.encode_categories(
        training_sequences[1]
    )

    index = fitted_preprocessor.categories.index(
        "home_decor"
    )

    assert encoded[0, index] == 1


def test_validation_only_category(
    fitted_preprocessor,
    validation_sequences,
):
    transformed = fitted_preprocessor.transform(
        validation_sequences
    )

    index = fitted_preprocessor.categories.index(
        "toys_games"
    )

    assert transformed[3][0, 3 + index] == 1


def test_validation_does_not_refit_scaler(
    fitted_preprocessor,
    validation_sequences,
):
    original_mean = fitted_preprocessor.scaler.mean_.copy()

    original_scale = fitted_preprocessor.scaler.scale_.copy()

    original_count = fitted_preprocessor.scaler.n_samples_seen_

    fitted_preprocessor.transform(validation_sequences)

    np.testing.assert_array_equal(
        original_mean,
        fitted_preprocessor.scaler.mean_,
    )

    np.testing.assert_array_equal(
        original_scale,
        fitted_preprocessor.scaler.scale_,
    )

    assert (
        original_count
        == fitted_preprocessor.scaler.n_samples_seen_
    )


def test_training_only_scaler_statistics(
    fitted_preprocessor,
    training_sequences,
):
    numeric = np.concatenate(
        [
            np.log1p(
                sequence[
                    [
                        "purchase_amount",
                        "purchase_gap_days",
                        "days_before_cutoff",
                    ]
                ].to_numpy(dtype=float)
            )
            for sequence in training_sequences.values()
        ]
    )

    np.testing.assert_allclose(
        fitted_preprocessor.scaler.mean_,
        numeric.mean(axis=0),
    )


def test_transform_before_fit(validation_sequences):
    with pytest.raises(NotFittedError):
        LSTMPreprocessor().transform(
            validation_sequences
        )


def test_single_sequence_before_fit(training_sequences):
    with pytest.raises(NotFittedError):
        LSTMPreprocessor().transform_sequence(
            training_sequences[1]
        )


def test_empty_collection():
    with pytest.raises(ValueError):
        LSTMPreprocessor().fit({})


def test_invalid_collection_type():
    with pytest.raises(TypeError):
        LSTMPreprocessor().fit([])


def test_invalid_sequence_type():
    with pytest.raises(TypeError):
        LSTMPreprocessor().fit({1: [1, 2]})


def test_empty_sequence(training_sequences):
    training_sequences[1] = (
        training_sequences[1].iloc[:0]
    )

    with pytest.raises(ValueError):
        LSTMPreprocessor().fit(training_sequences)


def test_excessive_sequence_length(training_sequences):
    training_sequences[1] = pd.concat(
        [training_sequences[1]] * 34,
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        LSTMPreprocessor().fit(training_sequences)


def test_missing_feature(training_sequences):
    training_sequences[1] = (
        training_sequences[1].drop(
            columns=["purchase_amount"]
        )
    )

    with pytest.raises(ValueError):
        LSTMPreprocessor().fit(training_sequences)


@pytest.mark.parametrize(
    "column,value",
    [
        ("purchase_amount", np.nan),
        ("purchase_amount", np.inf),
        ("purchase_amount", -np.inf),
        ("purchase_amount", 0.0),
        ("purchase_amount", -10.0),
        ("purchase_gap_days", -1.0),
        ("days_before_cutoff", 0.0),
        ("days_before_cutoff", -1.0),
        ("category", "invalid_category"),
        ("category", None),
    ],
)
def test_invalid_feature_values(
    training_sequences,
    column,
    value,
):
    training_sequences[1].loc[0, column] = value

    with pytest.raises(ValueError):
        LSTMPreprocessor().fit(training_sequences)


@pytest.mark.parametrize(
    "customer_id",
    [True, "1", 1.5, None],
)
def test_invalid_customer_identifier(
    training_sequences,
    customer_id,
):
    with pytest.raises(ValueError):
        LSTMPreprocessor().fit(
            {customer_id: training_sequences[1]}
        )


def test_customer_identifier_mismatch(training_sequences):
    with pytest.raises(ValueError):
        LSTMPreprocessor().fit(
            {99: training_sequences[1]}
        )


def test_single_event_sequence(training_sequences):
    sequence = training_sequences[1].iloc[[0]]

    transformed = LSTMPreprocessor().fit_transform(
        {1: sequence}
    )

    assert transformed[1].shape == (1, 11)

    assert np.isfinite(transformed[1]).all()


def test_constant_features(training_sequences):
    sequence = training_sequences[1].iloc[[0]]

    transformed = LSTMPreprocessor().fit_transform(
        {1: sequence}
    )

    np.testing.assert_array_equal(
        transformed[1][:, :3],
        np.zeros((1, 3)),
    )


def test_fit_transform_consistency(training_sequences):
    first = LSTMPreprocessor().fit_transform(
        training_sequences
    )

    second = LSTMPreprocessor().fit(
        training_sequences
    ).transform(training_sequences)

    for customer_id in first:

        np.testing.assert_array_equal(
            first[customer_id],
            second[customer_id],
        )


def test_input_data_unchanged(training_sequences):
    original = {
        customer_id: sequence.copy(deep=True)
        for customer_id, sequence
        in training_sequences.items()
    }

    LSTMPreprocessor().fit_transform(
        training_sequences
    )

    for customer_id in original:

        pd.testing.assert_frame_equal(
            original[customer_id],
            training_sequences[customer_id],
        )


def test_repeatable_transformation(
    fitted_preprocessor,
    validation_sequences,
):
    first = fitted_preprocessor.transform(
        validation_sequences
    )

    second = fitted_preprocessor.transform(
        validation_sequences
    )

    np.testing.assert_array_equal(
        first[3],
        second[3],
    )


def test_customer_order_preserved(training_sequences):
    reversed_sequences = {
        2: training_sequences[2],
        1: training_sequences[1],
    }

    transformed = LSTMPreprocessor().fit_transform(
        reversed_sequences
    )

    assert list(transformed) == [2, 1]


def test_joblib_serialization(
    fitted_preprocessor,
    validation_sequences,
    tmp_path,
):
    path = tmp_path / "preprocessor.joblib"

    expected = fitted_preprocessor.transform(
        validation_sequences
    )

    joblib.dump(fitted_preprocessor, path)

    restored = joblib.load(path)

    actual = restored.transform(
        validation_sequences
    )

    assert restored.feature_names == (
        fitted_preprocessor.feature_names
    )

    np.testing.assert_array_equal(
        expected[3],
        actual[3],
    )