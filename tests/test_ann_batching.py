
"""Tests for deterministic and complete ANN mini-batches."""

import pytest
import torch

from src.models.ann_batching import (
    SafeBatchSampler,
    build_training_loader,
    build_validation_loader,
    validate_tensor_partition,
)
from src.models.ann_dataset import ANNPartition


def make_partition(
    size: int,
    input_dim: int = 5,
) -> ANNPartition:
    """Create synthetic customer tensors with identifiable rows."""

    features = torch.arange(
        size,
        dtype=torch.float32,
    ).reshape(-1, 1).repeat(
        1,
        input_dim,
    )

    labels = (
        torch.arange(size) % 2
    ).float()

    return ANNPartition(
        features=features,
        labels=labels,
        customer_ids=tuple(range(size)),
    )


@pytest.mark.parametrize(
    "size,batch_size,expected_sizes",
    [
        (2, 64, [2]),
        (3, 64, [3]),
        (64, 64, [64]),
        (65, 64, [63, 2]),
        (128, 64, [64, 64]),
        (129, 64, [64, 63, 2]),
        (130, 64, [64, 64, 2]),
        (3, 2, [3]),
        (5, 2, [2, 3]),
        (7, 3, [3, 2, 2]),
        (3656, 64, [64] * 57 + [8]),
    ],
)
def test_safe_batch_sizes(
    size: int,
    batch_size: int,
    expected_sizes: list[int],
) -> None:
    sampler = SafeBatchSampler(
        num_samples=size,
        batch_size=batch_size,
        seed=42,
        shuffle=False,
    )

    batches = list(sampler)

    assert [
        len(batch) for batch in batches
    ] == expected_sizes

    assert len(sampler) == len(batches)

    assert all(
        len(batch) >= 2
        for batch in batches
    )

    indices = [
        index
        for batch in batches
        for index in batch
    ]

    assert indices == list(range(size))


@pytest.mark.parametrize(
    "size",
    [0, 1, -1, True, 2.5],
)
def test_invalid_sample_count(size) -> None:
    with pytest.raises(ValueError):
        SafeBatchSampler(
            size,
            64,
            42,
        )


@pytest.mark.parametrize(
    "batch_size",
    [0, 1, -1, True, 2.5],
)
def test_invalid_batch_size(batch_size) -> None:
    with pytest.raises(ValueError):
        SafeBatchSampler(
            100,
            batch_size,
            42,
        )


def test_invalid_shuffle() -> None:
    with pytest.raises(ValueError):
        SafeBatchSampler(
            100,
            64,
            42,
            shuffle="true",
        )


def test_invalid_sampler_seed() -> None:
    with pytest.raises(ValueError):
        SafeBatchSampler(
            100,
            64,
            -1,
        )


@pytest.mark.parametrize(
    "epoch",
    [-1, True, 1.5, "1"],
)
def test_invalid_epoch(epoch) -> None:
    sampler = SafeBatchSampler(
        100,
        64,
        42,
    )

    with pytest.raises(ValueError):
        sampler.set_epoch(epoch)


def test_same_seed_same_batches() -> None:
    first = SafeBatchSampler(
        100,
        16,
        42,
    )

    second = SafeBatchSampler(
        100,
        16,
        42,
    )

    assert list(first) == list(second)


def test_different_seed_different_batches() -> None:
    first = SafeBatchSampler(
        100,
        16,
        42,
    )

    second = SafeBatchSampler(
        100,
        16,
        43,
    )

    assert list(first) != list(second)


def test_epoch_specific_shuffling() -> None:
    sampler = SafeBatchSampler(
        100,
        16,
        42,
    )

    sampler.set_epoch(0)

    first = list(sampler)

    sampler.set_epoch(1)

    second = list(sampler)

    assert first != second

    sampler.set_epoch(0)

    assert list(sampler) == first


def test_shuffled_customer_coverage() -> None:
    sampler = SafeBatchSampler(
        129,
        64,
        42,
    )

    for epoch in range(5):

        sampler.set_epoch(epoch)

        indices = [
            index
            for batch in sampler
            for index in batch
        ]

        assert len(indices) == 129

        assert sorted(indices) == list(
            range(129)
        )


def test_seed_wraparound() -> None:
    sampler = SafeBatchSampler(
        100,
        16,
        2**32 - 1,
    )

    sampler.set_epoch(1)

    expected = SafeBatchSampler(
        100,
        16,
        0,
    )

    assert list(sampler) == list(expected)


def test_valid_tensor_partition() -> None:
    validate_tensor_partition(
        make_partition(10)
    )


def test_invalid_feature_dimensions() -> None:
    partition = make_partition(10)

    partition.features = torch.ones(10)

    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        validate_tensor_partition(partition)


def test_invalid_label_dimensions() -> None:
    partition = make_partition(10)

    partition.labels = torch.ones(10, 1)

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        validate_tensor_partition(partition)


def test_empty_partition() -> None:
    partition = make_partition(0)

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        validate_tensor_partition(partition)


def test_empty_feature_dimension() -> None:
    partition = make_partition(10, 0)

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        validate_tensor_partition(partition)


def test_partition_length_mismatch() -> None:
    partition = make_partition(10)

    partition.labels = torch.ones(9)

    with pytest.raises(
        ValueError,
        match="lengths do not match",
    ):
        validate_tensor_partition(partition)


def test_duplicate_customer_ids() -> None:
    partition = make_partition(10)

    partition.customer_ids = (1,) * 10

    with pytest.raises(
        ValueError,
        match="Duplicate customer",
    ):
        validate_tensor_partition(partition)


def test_invalid_feature_dtype() -> None:
    partition = make_partition(10)

    partition.features = (
        partition.features.double()
    )

    with pytest.raises(
        ValueError,
        match="float32",
    ):
        validate_tensor_partition(partition)


def test_invalid_label_dtype() -> None:
    partition = make_partition(10)

    partition.labels = (
        partition.labels.long()
    )

    with pytest.raises(
        ValueError,
        match="float32",
    ):
        validate_tensor_partition(partition)


def test_non_cpu_partition() -> None:
    partition = make_partition(10)

    partition.features = torch.empty(
        (10, 5),
        device="meta",
    )

    with pytest.raises(
        ValueError,
        match="must be on CPU",
    ):
        validate_tensor_partition(partition)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_non_finite_features(value: float) -> None:
    partition = make_partition(10)

    partition.features[0, 0] = value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        validate_tensor_partition(partition)


def test_non_finite_labels() -> None:
    partition = make_partition(10)

    partition.labels[0] = float("nan")

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        validate_tensor_partition(partition)


def test_non_binary_labels() -> None:
    partition = make_partition(10)

    partition.labels[0] = 2

    with pytest.raises(
        ValueError,
        match="binary",
    ):
        validate_tensor_partition(partition)


def test_training_loader() -> None:
    partition = make_partition(129)

    loader, sampler = build_training_loader(
        partition
    )

    batches = list(loader)

    assert len(batches) == len(sampler)

    assert [
        len(features)
        for features, _ in batches
    ] == [64, 63, 2]

    indices = torch.cat([
        features[:, 0]
        for features, _ in batches
    ]).tolist()

    assert sorted(indices) == list(
        range(129)
    )


def test_training_loader_label_alignment() -> None:
    partition = make_partition(129)

    loader, _ = build_training_loader(
        partition
    )

    for features, labels in loader:

        assert torch.equal(
            features[:, 0] % 2,
            labels,
        )


def test_training_loader_reproducibility() -> None:
    partition = make_partition(129)

    first, _ = build_training_loader(
        partition,
        seed=42,
    )

    second, _ = build_training_loader(
        partition,
        seed=42,
    )

    first_features = torch.cat([
        features
        for features, _ in first
    ])

    second_features = torch.cat([
        features
        for features, _ in second
    ])

    assert torch.equal(
        first_features,
        second_features,
    )


def test_training_loader_single_sample() -> None:
    with pytest.raises(
        ValueError,
        match="At least two",
    ):
        build_training_loader(
            make_partition(1)
        )


def test_validation_loader_order() -> None:
    partition = make_partition(129)

    loader = build_validation_loader(
        partition
    )

    batches = list(loader)

    assert [
        len(features)
        for features, _ in batches
    ] == [64, 64, 1]

    features = torch.cat([
        batch_features
        for batch_features, _ in batches
    ])

    labels = torch.cat([
        batch_labels
        for _, batch_labels in batches
    ])

    assert torch.equal(
        features,
        partition.features,
    )

    assert torch.equal(
        labels,
        partition.labels,
    )


def test_single_customer_validation() -> None:
    loader = build_validation_loader(
        make_partition(1)
    )

    batches = list(loader)

    assert len(batches) == 1

    assert batches[0][0].shape == (1, 5)


def test_invalid_validation_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.models.ann_batching.load_config",
        lambda: {
            "modeling": {
                "ann": {
                    "batch_size": 1,
                },
            },
            "project": {
                "random_seed": 42,
            },
        },
    )

    with pytest.raises(
        ValueError,
        match="Invalid validation batch size",
    ):
        build_validation_loader(
            make_partition(10)
        )
