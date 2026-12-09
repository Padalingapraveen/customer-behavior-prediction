"""PyTorch LSTM architecture for next purchase timing prediction."""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.reproducibility import (
    configure_cpu_threads,
    configure_deterministic_execution,
    resolve_device,
    set_random_seed,
    validate_seed,
)


logger = get_logger(__name__)


def validate_positive_integer(
    value: int,
    name: str,
) -> None:
    """Validate positive integer architecture settings."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be a positive integer."
        )


def validate_dropout(dropout: float) -> None:
    """Validate the configured dropout probability."""

    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(dropout)
        or not 0 <= dropout < 1
    ):
        raise ValueError(
            "Dropout must be finite and in [0, 1)."
        )


class PurchaseTimingLSTM(nn.Module):
    """Predict purchase timing from historical event sequences."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        horizon: int,
        max_sequence_length: int,
    ) -> None:
        """Initialize recurrent layers and regression head."""

        super().__init__()

        validate_positive_integer(
            input_dim,
            "Input dimension",
        )

        validate_positive_integer(
            hidden_size,
            "Hidden size",
        )

        validate_positive_integer(
            num_layers,
            "Number of layers",
        )

        validate_positive_integer(
            horizon,
            "Prediction horizon",
        )

        validate_positive_integer(
            max_sequence_length,
            "Maximum sequence length",
        )

        validate_dropout(dropout)

        self.input_dim = input_dim

        self.hidden_size = hidden_size

        self.num_layers = num_layers

        self.horizon = horizon

        self.max_sequence_length = max_sequence_length

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            ),
            bidirectional=False,
        )

        self.dropout = nn.Dropout(
            p=dropout
        )

        self.regression_head = nn.Linear(
            hidden_size,
            1,
        )

    def validate_inputs(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        """Validate padded sequences and actual sequence lengths."""

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "Features must be a PyTorch tensor."
            )

        if not isinstance(lengths, torch.Tensor):
            raise TypeError(
                "Lengths must be a PyTorch tensor."
            )

        if features.ndim != 3:
            raise ValueError(
                "Features must have shape "
                "(batch, sequence, features)."
            )

        batch_size, sequence_length, input_dim = (
            features.shape
        )

        if batch_size == 0:
            raise ValueError(
                "Batch cannot be empty."
            )

        if not (
            1 <= sequence_length
            <= self.max_sequence_length
        ):
            raise ValueError(
                "Invalid padded sequence length."
            )

        if input_dim != self.input_dim:
            raise ValueError(
                "Unexpected input feature dimension."
            )

        if features.dtype != torch.float32:
            raise ValueError(
                "Features must use float32."
            )

        if features.device.type != "cpu":
            raise ValueError(
                "Features must be stored on CPU."
            )

        if not torch.isfinite(features).all():
            raise ValueError(
                "Features contain nonfinite values."
            )

        if lengths.ndim != 1:
            raise ValueError(
                "Lengths must be one-dimensional."
            )

        if len(lengths) != batch_size:
            raise ValueError(
                "Sequence length count does not match batch size."
            )

        if lengths.dtype != torch.long:
            raise ValueError(
                "Lengths must use torch.long."
            )

        if lengths.device.type != "cpu":
            raise ValueError(
                "Sequence lengths must be stored on CPU."
            )

        if (
            torch.any(lengths < 1)
            or torch.any(lengths > sequence_length)
        ):
            raise ValueError(
                "Actual sequence lengths are invalid."
            )

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Predict days until the next observed purchase."""

        self.validate_inputs(
            features,
            lengths,
        )

        packed = pack_padded_sequence(
            features,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )

        _, (hidden, _) = self.lstm(packed)

        representation = hidden[-1]

        representation = self.dropout(
            representation
        )

        logits = self.regression_head(
            representation
        ).squeeze(-1)

        predictions = (
            torch.sigmoid(logits)
            * self.horizon
        )

        if predictions.shape != (
            features.shape[0],
        ):
            raise RuntimeError(
                "Unexpected LSTM prediction shape."
            )

        if not torch.isfinite(predictions).all():
            raise RuntimeError(
                "LSTM produced nonfinite predictions."
            )

        return predictions


def build_lstm(
    input_dim: int,
) -> PurchaseTimingLSTM:
    """Build an LSTM using the project configuration."""

    config = load_config()

    settings = config["modeling"]["lstm"]

    model = PurchaseTimingLSTM(
        input_dim=input_dim,
        hidden_size=settings["hidden_size"],
        num_layers=settings["num_layers"],
        dropout=settings["dropout"],
        horizon=config["features"]["churn_window_days"],
        max_sequence_length=settings[
            "max_sequence_length"
        ],
    )

    logger.info(
        "LSTM initialized | input_dim=%d | "
        "hidden_size=%d | layers=%d | "
        "parameters=%d",
        model.input_dim,
        model.hidden_size,
        model.num_layers,
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    )

    return model


def configure_lstm_runtime(
    seed: int | None = None,
) -> torch.device:
    """Configure reproducible CPU execution for LSTM."""

    config = load_config()

    settings = config["modeling"]["lstm"]

    selected_seed = (
        config["project"]["random_seed"]
        if seed is None
        else seed
    )

    validate_seed(selected_seed)

    device = resolve_device(
        settings["device"]
    )

    configure_cpu_threads(
        settings["num_threads"]
    )

    configure_deterministic_execution(
        settings["deterministic"]
    )

    set_random_seed(selected_seed)

    logger.info(
        "LSTM runtime configured: device=%s, seed=%d",
        device,
        selected_seed,
    )

    return device
