
"""Deterministic mini-batch management for ANN training."""

from collections.abc import Iterator

import torch
from torch.utils.data import (
    DataLoader,
    Sampler,
    TensorDataset,
)

from src.models.ann_dataset import ANNPartition
from src.utils.config import load_config
from src.utils.reproducibility import (
    create_generator,
    validate_seed,
)


class SafeBatchSampler(Sampler[list[int]]):
    """Generate reproducible batches without singleton batches."""

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        seed: int,
        shuffle: bool = True,
    ) -> None:
        """Initialize safe training batch settings."""

        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples < 2
        ):
            raise ValueError(
                "At least two training samples are required"
            )

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 2
        ):
            raise ValueError(
                "Batch size must be an integer of at least two"
            )

        if not isinstance(shuffle, bool):
            raise ValueError(
                "Shuffle must be boolean"
            )

        validate_seed(seed)

        self.num_samples = num_samples
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used for deterministic shuffling."""

        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch < 0
        ):
            raise ValueError(
                "Epoch must be a non-negative integer"
            )

        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        """Yield complete, non-overlapping training batches."""

        if self.shuffle:

            epoch_seed = (
                self.seed + self.epoch
            ) % (2**32)

            generator = create_generator(
                epoch_seed
            )

            indices = torch.randperm(
                self.num_samples,
                generator=generator,
            ).tolist()

        else:

            indices = list(
                range(self.num_samples)
            )

        batches = [
            indices[start:start + self.batch_size]
            for start in range(
                0,
                self.num_samples,
                self.batch_size,
            )
        ]

        # Prevent singleton batches during batch normalization.
        if len(batches[-1]) == 1:

            if len(batches[-2]) > 2:

                moved = batches[-2].pop()

                batches[-1].insert(
                    0,
                    moved,
                )

            else:

                batches[-2].extend(
                    batches.pop()
                )

        yield from batches

    def __len__(self) -> int:
        """Return the number of batches produced per epoch."""

        full_batches, remainder = divmod(
            self.num_samples,
            self.batch_size,
        )

        if remainder == 0:
            return full_batches

        if (
            remainder == 1
            and self.batch_size == 2
        ):
            return full_batches

        return full_batches + 1


def validate_tensor_partition(
    partition: ANNPartition,
) -> None:
    """Validate tensors before constructing a data loader."""

    features = partition.features
    labels = partition.labels

    if features.ndim != 2:
        raise ValueError(
            "Features must be two-dimensional"
        )

    if labels.ndim != 1:
        raise ValueError(
            "Labels must be one-dimensional"
        )

    if (
        len(features) == 0
        or features.shape[1] == 0
    ):
        raise ValueError(
            "Feature tensor cannot be empty"
        )

    if not (
        len(features)
        == len(labels)
        == len(partition.customer_ids)
    ):
        raise ValueError(
            "Partition lengths do not match"
        )

    if len(set(partition.customer_ids)) != len(
        partition.customer_ids
    ):
        raise ValueError(
            "Duplicate customer identifiers"
        )

    if (
        features.dtype != torch.float32
        or labels.dtype != torch.float32
    ):
        raise ValueError(
            "ANN tensors must use float32"
        )

    if (
        features.device.type != "cpu"
        or labels.device.type != "cpu"
    ):
        raise ValueError(
            "ANN input tensors must be on CPU"
        )

    if (
        not torch.isfinite(features).all()
        or not torch.isfinite(labels).all()
    ):
        raise ValueError(
            "Partition contains non-finite values"
        )

    if not (
        (labels == 0) | (labels == 1)
    ).all():
        raise ValueError(
            "Labels must be binary"
        )


def build_training_loader(
    partition: ANNPartition,
    seed: int | None = None,
) -> tuple[DataLoader, SafeBatchSampler]:
    """Create a reproducible loader preserving every customer."""

    validate_tensor_partition(partition)

    config = load_config()

    settings = config["modeling"]["ann"]

    selected_seed = (
        config["project"]["random_seed"]
        if seed is None
        else seed
    )

    sampler = SafeBatchSampler(
        num_samples=len(partition),
        batch_size=settings["batch_size"],
        seed=selected_seed,
        shuffle=True,
    )

    dataset = TensorDataset(
        partition.features,
        partition.labels,
    )

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        generator=create_generator(selected_seed),
    )

    return loader, sampler


def build_validation_loader(
    partition: ANNPartition,
) -> DataLoader:
    """Create an ordered validation loader without dropping rows."""

    validate_tensor_partition(partition)

    config = load_config()

    batch_size = config["modeling"]["ann"][
        "batch_size"
    ]

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 2
    ):
        raise ValueError(
            "Invalid validation batch size"
        )

    dataset = TensorDataset(
        partition.features,
        partition.labels,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        generator=create_generator(
            config["project"]["random_seed"]
        ),
    )
