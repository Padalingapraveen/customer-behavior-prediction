"""Deterministic batching for customer autoencoder training."""

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset

from src.models.autoencoder_dataset import get_autoencoder_features
from src.models.autoencoder_preprocessing import AutoencoderPartition
from src.utils.config import load_config
from src.utils.reproducibility import create_generator, validate_seed


@dataclass
class AutoencoderBatch:
    """Store customer features and aligned identifiers."""

    features: torch.Tensor
    customer_ids: tuple[int, ...]

    @property
    def batch_size(self) -> int:
        """Return the number of customers in the batch."""

        return len(self.customer_ids)


def validate_autoencoder_partition(
    partition: AutoencoderPartition,
) -> None:
    """Validate a prepared autoencoder partition."""

    if not isinstance(partition, AutoencoderPartition):
        raise TypeError("Expected AutoencoderPartition.")

    features = partition.features

    if not isinstance(features, torch.Tensor):
        raise TypeError("Features must be a tensor.")

    if features.ndim != 2:
        raise ValueError("Features must be two-dimensional.")

    if features.shape[0] == 0:
        raise ValueError("Partition cannot be empty.")

    if features.shape[1] != len(get_autoencoder_features()):
        raise ValueError("Invalid feature dimension.")

    if features.dtype != torch.float32:
        raise ValueError("Features must use float32.")

    if features.device.type != "cpu":
        raise ValueError("Features must use CPU.")

    if not torch.isfinite(features).all().item():
        raise ValueError("Features contain non-finite values.")

    if features.requires_grad:
        raise ValueError("Input features must not require gradients.")

    if not isinstance(partition.customer_ids, tuple):
        raise TypeError("Customer identifiers must be a tuple.")

    if len(features) != len(partition.customer_ids):
        raise ValueError("Customer and feature alignment mismatch.")

    for customer_id in partition.customer_ids:

        if (
            isinstance(customer_id, bool)
            or not isinstance(customer_id, int)
            or customer_id <= 0
        ):
            raise ValueError("Invalid customer identifier.")

    if len(set(partition.customer_ids)) != len(partition):
        raise ValueError("Duplicate customer identifiers.")


class AutoencoderDataset(Dataset):
    """Expose standardized customer features without labels."""

    def __init__(
        self,
        partition: AutoencoderPartition,
    ) -> None:
        """Initialize a validated customer dataset."""

        validate_autoencoder_partition(partition)

        self.features = partition.features.detach().clone()
        self.customer_ids = partition.customer_ids

    def __len__(self) -> int:
        """Return the number of customers."""

        return len(self.customer_ids)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, int]:
        """Return one customer feature vector and identifier."""

        return (
            self.features[index],
            self.customer_ids[index],
        )


def collate_autoencoder_batch(
    samples: list[tuple[torch.Tensor, int]],
) -> AutoencoderBatch:
    """Combine individual customers into an aligned batch."""

    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    features = torch.stack(
        [sample[0] for sample in samples]
    )

    customer_ids = tuple(
        sample[1] for sample in samples
    )

    validate_autoencoder_partition(
        AutoencoderPartition(
            features=features,
            customer_ids=customer_ids,
        )
    )

    return AutoencoderBatch(
        features=features,
        customer_ids=customer_ids,
    )


def build_autoencoder_loader(
    partition: AutoencoderPartition,
    training: bool,
    seed: int | None = None,
) -> DataLoader:
    """Create a deterministic loader preserving every customer."""

    if not isinstance(training, bool):
        raise ValueError("Training flag must be boolean.")

    config = load_config()

    settings = config["modeling"]["autoencoder"]

    batch_size = settings["batch_size"]

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("Invalid autoencoder batch size.")

    selected_seed = (
        config["project"]["random_seed"]
        if seed is None
        else seed
    )

    validate_seed(selected_seed)

    dataset = AutoencoderDataset(partition)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        drop_last=False,
        num_workers=0,
        generator=create_generator(selected_seed),
        collate_fn=collate_autoencoder_batch,
    )