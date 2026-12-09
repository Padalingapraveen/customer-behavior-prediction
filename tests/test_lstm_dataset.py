"""Tests for LSTM dataset preparation and target alignment."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.lstm_dataset import (
    LSTMDataset,
    LSTMRawData,
    extract_timing_targets,
    prepare_lstm_partitions,
    select_timing_customers,
)


@pytest.fixture
def sequences():
    return {
        2: np.ones((3, 11), dtype=np.float32),
        1: np.zeros((5, 11), dtype=np.float32),
    }


@pytest.fixture
def targets():
    return pd.Series(
        [25.0, 10.0],
        index=[2, 1],
    )


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "customer_id": [3, 1, 2],
            "prediction_date": pd.to_datetime(
                ["2011-09-01"] * 3
            ),
            "churn_label": [1, 0, 0],
            "next_purchase_days": [
                np.nan,
                10.0,
                25.0,
            ],
        }
    )


def make_sequence(
    customer_id,
    amount=100.0,
):
    return pd.DataFrame(
        {
            "customer_id": [customer_id],
            "purchase_amount": [amount],
            "purchase_gap_days": [0.0],
            "days_before_cutoff": [20.0],
            "category": ["home_decor"],
        }
    )


def test_dataset_length(sequences, targets):
    dataset = LSTMDataset(sequences, targets)

    assert len(dataset) == 2


def test_customer_order(sequences, targets):
    dataset = LSTMDataset(sequences, targets)

    assert dataset.customer_ids == (1, 2)


def test_target_alignment(sequences, targets):
    dataset = LSTMDataset(sequences, targets)

    sequence, target, customer = dataset[0]

    assert customer == 1
    assert target.item() == 10.0
    assert sequence.shape == (5, 11)

    sequence, target, customer = dataset[1]

    assert customer == 2
    assert target.item() == 25.0
    assert sequence.shape == (3, 11)


def test_tensor_dtype(sequences, targets):
    dataset = LSTMDataset(sequences, targets)

    sequence, target, _ = dataset[0]

    assert sequence.dtype == torch.float32
    assert target.dtype == torch.float32


def test_input_dimension(sequences, targets):
    dataset = LSTMDataset(sequences, targets)

    assert dataset.input_dim == 11


def test_sequence_copy(sequences, targets):
    dataset = LSTMDataset(sequences, targets)

    sequences[1][:] = 999

    assert torch.all(dataset[0][0] == 0)


def test_empty_dataset():
    with pytest.raises(ValueError):
        LSTMDataset(
            {},
            pd.Series(dtype=float),
        )


def test_customer_mismatch(sequences, targets):
    with pytest.raises(ValueError):
        LSTMDataset(
            sequences,
            targets.rename(index={2: 99}),
        )


def test_duplicate_target_ids(sequences):
    targets = pd.Series(
        [10.0, 20.0],
        index=[1, 1],
    )

    with pytest.raises(ValueError):
        LSTMDataset(sequences, targets)


def test_missing_target_ids(sequences):
    targets = pd.Series(
        [10.0, 20.0],
        index=[1, None],
    )

    with pytest.raises(ValueError):
        LSTMDataset(sequences, targets)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -1.0, 90.0, 100.0],
)
def test_invalid_targets(
    sequences,
    targets,
    value,
):
    targets.loc[1] = value

    with pytest.raises(ValueError):
        LSTMDataset(sequences, targets)


def test_zero_day_target(sequences, targets):
    targets.loc[1] = 0.0

    dataset = LSTMDataset(sequences, targets)

    assert dataset[0][1].item() == 0.0


@pytest.mark.parametrize(
    "shape",
    [(0, 11), (101, 11), (3, 10), (11,)],
)
def test_invalid_sequence_shape(
    sequences,
    targets,
    shape,
):
    sequences[1] = np.zeros(
        shape,
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        LSTMDataset(sequences, targets)


def test_invalid_sequence_type(sequences, targets):
    sequences[1] = [1, 2, 3]

    with pytest.raises(TypeError):
        LSTMDataset(sequences, targets)


def test_invalid_sequence_dtype(sequences, targets):
    sequences[1] = sequences[1].astype(np.float64)

    with pytest.raises(ValueError):
        LSTMDataset(sequences, targets)


def test_nonfinite_sequence(sequences, targets):
    sequences[1][0, 0] = np.inf

    with pytest.raises(ValueError):
        LSTMDataset(sequences, targets)


def test_select_observed_customers(frame):
    selected = select_timing_customers(frame)

    assert selected["customer_id"].tolist() == [1, 2]


def test_extract_targets(frame):
    targets = extract_timing_targets(frame)

    assert targets.to_dict() == {
        1: 10.0,
        2: 25.0,
    }


def test_missing_columns(frame):
    with pytest.raises(ValueError):
        select_timing_customers(
            frame.drop(columns=["churn_label"])
        )


def test_empty_partition(frame):
    with pytest.raises(ValueError):
        select_timing_customers(frame.iloc[:0])


def test_duplicate_customer(frame):
    frame.loc[0, "customer_id"] = 1

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_missing_customer(frame):
    frame.loc[0, "customer_id"] = np.nan

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_invalid_churn_label(frame):
    frame.loc[0, "churn_label"] = 2

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_inconsistent_churn_target(frame):
    frame.loc[0, "next_purchase_days"] = 20.0

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_no_observed_targets(frame):
    frame["churn_label"] = 1
    frame["next_purchase_days"] = np.nan

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_incorrect_prediction_date(frame):
    frame.loc[0, "prediction_date"] = pd.Timestamp(
        "2011-09-02"
    )

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_invalid_timing_horizon(frame):
    frame.loc[1, "next_purchase_days"] = 90.0

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_nonfinite_timing(frame):
    frame.loc[1, "next_purchase_days"] = np.inf

    with pytest.raises(ValueError):
        select_timing_customers(frame)


def test_original_frame_unchanged(frame):
    original = frame.copy(deep=True)

    select_timing_customers(frame)

    pd.testing.assert_frame_equal(
        original,
        frame,
    )


@pytest.fixture
def raw_data():
    return LSTMRawData(
        train_sequences={
            1: make_sequence(1, 100.0),
            2: make_sequence(2, 200.0),
        },
        validation_sequences={
            3: make_sequence(3, 10000.0),
        },
        train_targets=pd.Series(
            [10.0, 20.0],
            index=[1, 2],
        ),
        validation_targets=pd.Series(
            [30.0],
            index=[3],
        ),
    )


def test_prepare_partitions(raw_data):
    prepared = prepare_lstm_partitions(raw_data)

    assert len(prepared.train) == 2
    assert len(prepared.validation) == 1

    assert prepared.train.customer_ids == (1, 2)
    assert prepared.validation.customer_ids == (3,)


def test_training_only_preprocessing(raw_data):
    prepared = prepare_lstm_partitions(raw_data)

    expected = np.log1p(
        [100.0, 200.0]
    ).mean()

    assert prepared.preprocessor.scaler.mean_[0] == (
        pytest.approx(expected)
    )

    assert prepared.preprocessor.training_events_ == 2


def test_partition_overlap(raw_data):
    raw_data.validation_sequences[1] = make_sequence(1)

    with pytest.raises(ValueError):
        prepare_lstm_partitions(raw_data)


def test_training_target_mismatch(raw_data):
    raw_data.train_targets = pd.Series(
        [10.0],
        index=[1],
    )

    with pytest.raises(ValueError):
        prepare_lstm_partitions(raw_data)


def test_validation_target_mismatch(raw_data):
    raw_data.validation_targets = pd.Series(
        [30.0],
        index=[99],
    )

    with pytest.raises(ValueError):
        prepare_lstm_partitions(raw_data)