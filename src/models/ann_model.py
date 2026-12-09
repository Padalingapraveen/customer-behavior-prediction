
"""PyTorch neural network for customer churn prediction."""

import math

import torch
from torch import nn

from src.utils.config import load_config


class ChurnANN(nn.Module):
    """Feedforward neural network for binary churn classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[int],
        dropout: float = 0.3,
        batch_normalization: bool = True,
    ) -> None:
        """Initialize the configurable neural network."""

        super().__init__()

        if (
            isinstance(input_dim, bool)
            or not isinstance(input_dim, int)
            or input_dim <= 0
        ):
            raise ValueError(
                "Input dimension must be a positive integer"
            )

        if not isinstance(hidden_layers, list) or not hidden_layers:
            raise ValueError(
                "At least one hidden layer is required"
            )

        if any(
            isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            for size in hidden_layers
        ):
            raise ValueError(
                "Hidden layer sizes must be positive integers"
            )

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0 <= dropout < 1
        ):
            raise ValueError(
                "Dropout must be between zero and one"
            )

        if not isinstance(batch_normalization, bool):
            raise ValueError(
                "Batch normalization must be boolean"
            )

        self.input_dim = input_dim
        self.hidden_layers = hidden_layers.copy()
        self.dropout = float(dropout)
        self.batch_normalization = batch_normalization

        layers: list[nn.Module] = []

        previous_dim = input_dim

        for hidden_dim in self.hidden_layers:

            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            if self.batch_normalization:
                layers.append(
                    nn.BatchNorm1d(hidden_dim)
                )

            layers.append(nn.ReLU())

            if self.dropout > 0:
                layers.append(
                    nn.Dropout(self.dropout)
                )

            previous_dim = hidden_dim

        layers.append(
            nn.Linear(previous_dim, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Return one raw churn logit per customer."""

        if features.ndim != 2:
            raise ValueError(
                "Features must be a two-dimensional tensor"
            )

        if features.shape[0] == 0:
            raise ValueError(
                "Feature tensor cannot be empty"
            )

        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, "
                f"received {features.shape[1]}"
            )

        if not features.is_floating_point():
            raise ValueError(
                "Features must be floating-point tensors"
            )

        if not torch.isfinite(features).all():
            raise ValueError(
                "Features contain non-finite values"
            )

        if (
            self.training
            and self.batch_normalization
            and features.shape[0] < 2
        ):
            raise ValueError(
                "Batch normalization requires at least "
                "two samples during training"
            )

        logits = self.network(features)

        return logits.squeeze(-1)


def build_ann(input_dim: int) -> ChurnANN:
    """Build the ANN using the project configuration."""

    config = load_config()

    settings = config["modeling"]["ann"]

    if settings["activation"] != "relu":
        raise ValueError(
            "Unsupported ANN activation function"
        )

    return ChurnANN(
        input_dim=input_dim,
        hidden_layers=settings["hidden_layers"],
        dropout=settings["dropout"],
        batch_normalization=settings[
            "batch_normalization"
        ],
    )
