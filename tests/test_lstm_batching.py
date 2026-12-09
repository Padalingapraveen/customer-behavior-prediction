"""Tests for dynamic LSTM padding and deterministic batching."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn.utils.rnn import pack_padded_sequence

from src.models.lstm_batching import (
    build_lstm_loader,
    collate_lstm_batch,
)
from src.models.lstm_dataset import LSTMDataset


@pytest.fixture
def samples():
    return [
        (
            torch.ones((5, 11)),
            torch.tensor(10.0),
            1,
        ),
        (
            torch.ones((3, 11)) * 2,
            torch.tensor(20.0),
            2,
        ),
        (
            torch.ones((7, 11)) * 3,
            torch.tensor(30.0),
            3,
        ),
    ]


@pytest.fixture
def dataset():
    sequences = {
        customer: np.ones(
            ((customer % 10) + 1, 11),
            dtype=np.float32,
        )
        for customer in range(1, 66)
    }

    targets = pd.Series(
        {
            customer: float(customer)
            for customer in sequences
        }
    )

    return LSTMDataset(sequences, targets)


def test_batch_dimensions(samples):
    batch = collate_lstm_batch(samples)

    assert batch.features.shape == (3, 7, 11)
    assert batch.lengths.shape == (3,)
    assert batch.targets.shape == (3,)


def test_batch_size(samples):
    assert collate_lstm_batch(samples).batch_size == 3


def test_sequence_lengths(samples):
    batch = collate_lstm_batch(samples)

    assert batch.lengths.tolist() == [5, 3, 7]


def test_length_dtype(samples):
    batch = collate_lstm_batch(samples)

    assert batch.lengths.dtype == torch.long


def test_target_alignment(samples):
    batch = collate_lstm_batch(samples)

    assert batch.targets.tolist() == [
        10.0, 20.0, 30.0
    ]

    assert batch.customer_ids == (1, 2, 3)


def test_padding_values(samples):
    batch = collate_lstm_batch(samples)

    assert torch.all(batch.features[0, 5:] == 0)
    assert torch.all(batch.features[1, 3:] == 0)


def test_original_values_preserved(samples):
    batch = collate_lstm_batch(samples)

    for index, sample in enumerate(samples):

        sequence = sample[0]

        assert torch.equal(
            batch.features[index, :len(sequence)],
            sequence,
        )


def test_single_customer_batch(samples):
    batch = collate_lstm_batch(samples[:1])

    assert batch.features.shape == (1, 5, 11)
    assert batch.targets.shape == (1,)


def test_packed_sequence_compatibility(samples):
    batch = collate_lstm_batch(samples)

    packed = pack_padded_sequence(
        batch.features,
        batch.lengths,
        batch_first=True,
        enforce_sorted=False,
    )

    assert packed.data.shape == (15, 11)


def test_empty_batch():
    with pytest.raises(ValueError):
        collate_lstm_batch([])


@pytest.mark.parametrize(
    "sequence",
    [
        torch.ones(11),
        torch.ones((0, 11)),
        torch.ones((3, 10)),
        torch.ones((3, 11), dtype=torch.float64),
        torch.full((3, 11), float("inf")),
    ],
)
def test_invalid_sequences(samples, sequence):
    samples[1] = (
        sequence,
        samples[1][1],
        samples[1][2],
    )

    with pytest.raises(ValueError):
        collate_lstm_batch(samples)


@pytest.mark.parametrize(
    "target",
    [
        torch.tensor([10.0]),
        torch.tensor(10.0, dtype=torch.float64),
        torch.tensor(float("nan")),
    ],
)
def test_invalid_targets(samples, target):
    samples[1] = (
        samples[1][0],
        target,
        samples[1][2],
    )

    with pytest.raises(ValueError):
        collate_lstm_batch(samples)


def test_duplicate_customers(samples):
    samples[1] = (
        samples[1][0],
        samples[1][1],
        1,
    )

    with pytest.raises(ValueError):
        collate_lstm_batch(samples)


def collect_ids(loader):
    return [
        customer_id
        for batch in loader
        for customer_id in batch.customer_ids
    ]


def test_training_loader_coverage(dataset):
    loader = build_lstm_loader(
        dataset,
        training=True,
    )

    ids = collect_ids(loader)

    assert len(ids) == len(dataset)
    assert len(set(ids)) == len(dataset)

    assert set(ids) == set(dataset.customer_ids)


def test_validation_loader_order(dataset):
    loader = build_lstm_loader(
        dataset,
        training=False,
    )

    assert collect_ids(loader) == list(
        dataset.customer_ids
    )


def test_training_reproducibility(dataset):
    first = build_lstm_loader(
        dataset,
        training=True,
        seed=42,
    )

    second = build_lstm_loader(
        dataset,
        training=True,
        seed=42,
    )

    assert collect_ids(first) == collect_ids(second)


def test_different_seeds(dataset):
    first = build_lstm_loader(
        dataset,
        training=True,
        seed=42,
    )

    second = build_lstm_loader(
        dataset,
        training=True,
        seed=43,
    )

    assert collect_ids(first) != collect_ids(second)


def test_epoch_shuffling(dataset):
    loader = build_lstm_loader(
        dataset,
        training=True,
        seed=42,
    )

    first = collect_ids(loader)
    second = collect_ids(loader)

    assert first != second
    assert set(first) == set(second)


def test_final_singleton_retained(dataset):
    loader = build_lstm_loader(
        dataset,
        training=False,
    )

    sizes = [
        batch.batch_size
        for batch in loader
    ]

    assert sizes == [32, 32, 1]


def test_dynamic_padding(dataset):
    loader = build_lstm_loader(
        dataset,
        training=False,
    )

    for batch in loader:

        assert batch.features.shape[1] == (
            batch.lengths.max().item()
        )


def test_invalid_dataset():
    with pytest.raises(TypeError):
        build_lstm_loader(
            [],
            training=True,
        )


def test_invalid_training_flag(dataset):
    with pytest.raises(ValueError):
        build_lstm_loader(
            dataset,
            training="yes",
        )