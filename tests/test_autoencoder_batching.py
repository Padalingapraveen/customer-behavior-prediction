"""Tests for deterministic autoencoder batching."""

import pytest
import torch

from src.models.autoencoder_batching import (
    AutoencoderBatch,
    AutoencoderDataset,
    build_autoencoder_loader,
    collate_autoencoder_batch,
    validate_autoencoder_partition,
)
from src.models.autoencoder_preprocessing import AutoencoderPartition


@pytest.fixture
def partition() -> AutoencoderPartition:
    """Create a synthetic historical customer partition."""

    features = torch.arange(
        130 * 8,
        dtype=torch.float32,
    ).reshape(130, 8)

    return AutoencoderPartition(
        features=features,
        customer_ids=tuple(range(1001, 1131)),
    )


def collect_ids(loader) -> tuple[int, ...]:
    """Collect customer identifiers from every batch."""

    return tuple(
        customer_id
        for batch in loader
        for customer_id in batch.customer_ids
    )


def test_valid_partition(partition):
    validate_autoencoder_partition(partition)


def test_invalid_partition_type():
    with pytest.raises(TypeError):
        validate_autoencoder_partition(None)


@pytest.mark.parametrize(
    "shape",
    [(0, 8), (130, 7), (130,), (130, 8, 1)],
)
def test_invalid_dimensions(partition, shape):
    partition.features = torch.zeros(shape)

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


def test_invalid_dtype(partition):
    partition.features = partition.features.double()

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_features(partition, value):
    partition.features[0, 0] = value

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


def test_requires_grad(partition):
    partition.features.requires_grad_(True)

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


def test_customer_count_mismatch(partition):
    partition.customer_ids = partition.customer_ids[:-1]

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


def test_duplicate_customers(partition):
    partition.customer_ids = (1001,) * 130

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


@pytest.mark.parametrize(
    "customer_id",
    [0, -1, True, 1.5, "1001"],
)
def test_invalid_customer_id(partition, customer_id):
    partition.customer_ids = (
        customer_id,
        *partition.customer_ids[1:],
    )

    with pytest.raises(ValueError):
        validate_autoencoder_partition(partition)


def test_invalid_customer_container(partition):
    partition.customer_ids = list(partition.customer_ids)

    with pytest.raises(TypeError):
        validate_autoencoder_partition(partition)


def test_dataset_length(partition):
    dataset = AutoencoderDataset(partition)

    assert len(dataset) == 130


def test_dataset_alignment(partition):
    dataset = AutoencoderDataset(partition)

    features, customer_id = dataset[10]

    assert customer_id == partition.customer_ids[10]

    assert torch.equal(
        features,
        partition.features[10],
    )


def test_dataset_copies_features(partition):
    dataset = AutoencoderDataset(partition)

    original = dataset.features.clone()

    partition.features.zero_()

    assert torch.equal(
        dataset.features,
        original,
    )


def test_collate_batch(partition):
    dataset = AutoencoderDataset(partition)

    batch = collate_autoencoder_batch(
        [dataset[0], dataset[1]]
    )

    assert isinstance(batch, AutoencoderBatch)

    assert batch.batch_size == 2

    assert batch.features.shape == (2, 8)

    assert batch.customer_ids == (1001, 1002)


def test_empty_collate():
    with pytest.raises(ValueError):
        collate_autoencoder_batch([])


def test_duplicate_collate(partition):
    dataset = AutoencoderDataset(partition)

    with pytest.raises(ValueError):
        collate_autoencoder_batch(
            [dataset[0], dataset[0]]
        )


def test_validation_order(partition):
    loader = build_autoencoder_loader(
        partition,
        training=False,
    )

    assert collect_ids(loader) == partition.customer_ids


def test_training_coverage(partition):
    loader = build_autoencoder_loader(
        partition,
        training=True,
    )

    observed = collect_ids(loader)

    assert len(observed) == len(partition)

    assert set(observed) == set(partition.customer_ids)


def test_training_shuffled(partition):
    loader = build_autoencoder_loader(
        partition,
        training=True,
    )

    assert collect_ids(loader) != partition.customer_ids


def test_same_seed_same_order(partition):
    first = build_autoencoder_loader(
        partition,
        training=True,
        seed=42,
    )

    second = build_autoencoder_loader(
        partition,
        training=True,
        seed=42,
    )

    assert collect_ids(first) == collect_ids(second)


def test_different_seed_different_order(partition):
    first = build_autoencoder_loader(
        partition,
        training=True,
        seed=42,
    )

    second = build_autoencoder_loader(
        partition,
        training=True,
        seed=43,
    )

    assert collect_ids(first) != collect_ids(second)


def test_epoch_shuffle_changes(partition):
    loader = build_autoencoder_loader(
        partition,
        training=True,
        seed=42,
    )

    first = collect_ids(loader)

    second = collect_ids(loader)

    assert first != second


def test_epoch_sequence_reproducible(partition):
    first = build_autoencoder_loader(
        partition,
        training=True,
        seed=42,
    )

    second = build_autoencoder_loader(
        partition,
        training=True,
        seed=42,
    )

    for _ in range(3):

        assert collect_ids(first) == collect_ids(second)


def test_validation_order_repeated(partition):
    loader = build_autoencoder_loader(
        partition,
        training=False,
    )

    assert collect_ids(loader) == collect_ids(loader)


@pytest.mark.parametrize("training", [True, False])
def test_final_batch_preserved(partition, training):
    loader = build_autoencoder_loader(
        partition,
        training=training,
    )

    sizes = [
        batch.batch_size
        for batch in loader
    ]

    assert sizes == [64, 64, 2]


@pytest.mark.parametrize("training", [True, False])
def test_singleton_batch(training):
    partition = AutoencoderPartition(
        features=torch.zeros((65, 8)),
        customer_ids=tuple(range(1, 66)),
    )

    loader = build_autoencoder_loader(
        partition,
        training=training,
    )

    assert [
        batch.batch_size
        for batch in loader
    ] == [64, 1]


def test_single_customer():
    partition = AutoencoderPartition(
        features=torch.zeros((1, 8)),
        customer_ids=(1001,),
    )

    loader = build_autoencoder_loader(
        partition,
        training=True,
    )

    batch = next(iter(loader))

    assert batch.batch_size == 1


def test_batch_feature_alignment(partition):
    loader = build_autoencoder_loader(
        partition,
        training=True,
    )

    expected = dict(
        zip(
            partition.customer_ids,
            partition.features,
        )
    )

    for batch in loader:

        for index, customer_id in enumerate(
            batch.customer_ids
        ):

            assert torch.equal(
                batch.features[index],
                expected[customer_id],
            )


@pytest.mark.parametrize(
    "seed",
    [-1, True, 1.5, "42", 2**32],
)
def test_invalid_seed(partition, seed):
    with pytest.raises(ValueError):
        build_autoencoder_loader(
            partition,
            training=True,
            seed=seed,
        )


@pytest.mark.parametrize(
    "training",
    [1, "true", None],
)
def test_invalid_training_flag(partition, training):
    with pytest.raises(ValueError):
        build_autoencoder_loader(
            partition,
            training=training,
        )


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, True, 1.5, "64"],
)
def test_invalid_batch_size(
    partition,
    monkeypatch,
    batch_size,
):
    from src.models import autoencoder_batching

    config = autoencoder_batching.load_config()

    config["modeling"]["autoencoder"][
        "batch_size"
    ] = batch_size

    monkeypatch.setattr(
        autoencoder_batching,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        build_autoencoder_loader(
            partition,
            training=True,
        )


def test_loader_settings(partition):
    loader = build_autoencoder_loader(
        partition,
        training=True,
    )

    assert loader.num_workers == 0

    assert loader.drop_last is False

    assert loader.batch_size == 64