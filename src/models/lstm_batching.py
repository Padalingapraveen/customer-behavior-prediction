"""Dynamic padding and deterministic LSTM data loaders."""

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.models.lstm_dataset import LSTMDataset
from src.utils.config import load_config
from src.utils.reproducibility import create_generator


@dataclass
class LSTMBatch:
    """Store padded sequences and aligned batch information."""

    features: torch.Tensor
    lengths: torch.Tensor
    targets: torch.Tensor
    customer_ids: tuple[int, ...]

    @property
    def batch_size(self) -> int:
        """Return the number of customers in the batch."""

        return len(self.customer_ids)


def collate_lstm_batch(
    samples: list[
        tuple[torch.Tensor, torch.Tensor, int]
    ],
) -> LSTMBatch:
    """Pad variable-length sequences within a single batch."""

    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    sequences, targets, customer_ids = zip(*samples)

    input_dim = sequences[0].shape[-1]

    for sequence in sequences:

        if sequence.ndim != 2:
            raise ValueError(
                "Sequences must be two-dimensional."
            )

        if len(sequence) == 0:
            raise ValueError(
                "Empty purchase sequence."
            )

        if sequence.shape[1] != input_dim:
            raise ValueError(
                "Inconsistent sequence feature dimensions."
            )

        if sequence.dtype != torch.float32:
            raise ValueError(
                "Sequences must use float32."
            )

        if sequence.device.type != "cpu":
            raise ValueError(
                "Sequences must be stored on CPU."
            )

        if not torch.isfinite(sequence).all():
            raise ValueError(
                "Sequence contains nonfinite values."
            )

    for target in targets:

        if target.ndim != 0:
            raise ValueError(
                "Each target must be a scalar tensor."
            )

        if target.dtype != torch.float32:
            raise ValueError(
                "Targets must use float32."
            )

        if target.device.type != "cpu":
            raise ValueError(
                "Targets must be stored on CPU."
            )

        if not torch.isfinite(target):
            raise ValueError(
                "Target contains a nonfinite value."
            )

    if len(set(customer_ids)) != len(customer_ids):
        raise ValueError(
            "Duplicate customer identifiers in batch."
        )

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long,
    )

    features = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0.0,
    )

    target_tensor = torch.stack(targets)

    return LSTMBatch(
        features=features,
        lengths=lengths,
        targets=target_tensor,
        customer_ids=tuple(customer_ids),
    )


def build_lstm_loader(
    dataset: LSTMDataset,
    training: bool,
    seed: int | None = None,
) -> DataLoader:
    """Create a reproducible training or validation loader."""

    if not isinstance(dataset, LSTMDataset):
        raise TypeError("Expected an LSTMDataset.")

    if not isinstance(training, bool):
        raise ValueError(
            "Training flag must be boolean."
        )

    if len(dataset) == 0:
        raise ValueError("Dataset cannot be empty.")

    config = load_config()

    batch_size = config["modeling"]["lstm"][
        "batch_size"
    ]

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("Invalid LSTM batch size.")

    if seed is None:
        seed = config["project"]["random_seed"]

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_lstm_batch,
        generator=create_generator(seed),
    )