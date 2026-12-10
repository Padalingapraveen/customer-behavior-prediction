"""Validation-loss early stopping for customer autoencoder."""

from math import isfinite

import torch
from torch import nn

from src.utils.config import load_config


class AutoencoderEarlyStopping:
    """Preserve the lowest-loss model and monitor training progress."""

    def __init__(
        self,
        patience: int,
        min_delta: float,
    ) -> None:
        """Initialize early stopping settings."""

        if (
            isinstance(patience, bool)
            or not isinstance(patience, int)
            or patience <= 0
        ):
            raise ValueError(
                "Patience must be a positive integer."
            )

        if (
            isinstance(min_delta, bool)
            or not isinstance(min_delta, (int, float))
            or not isfinite(min_delta)
            or min_delta < 0
        ):
            raise ValueError(
                "Minimum delta must be finite and nonnegative."
            )

        self.patience = patience
        self.min_delta = float(min_delta)

        self.best_score: float | None = None
        self.reference_score: float | None = None

        self.best_epoch = 0
        self.last_epoch = 0
        self.counter = 0

        self.should_stop = False

        self.best_state: dict[
            str, torch.Tensor
        ] | None = None

    def update(
        self,
        score: float,
        model: nn.Module,
        epoch: int,
    ) -> bool:
        """Update the best checkpoint and patience counter."""

        if self.should_stop:
            raise RuntimeError(
                "Early stopping has already triggered."
            )

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not isfinite(score)
            or score < 0
        ):
            raise ValueError(
                "Validation loss must be finite and nonnegative."
            )

        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch != self.last_epoch + 1
        ):
            raise ValueError(
                "Epochs must be consecutive positive integers."
            )

        if (
            self.best_score is None
            or score < self.best_score
        ):
            state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

            if not state:
                raise ValueError(
                    "Model checkpoint cannot be empty."
                )

            if not all(
                torch.isfinite(value).all().item()
                for value in state.values()
            ):
                raise FloatingPointError(
                    "Checkpoint contains nonfinite values."
                )

            self.best_state = state
            self.best_score = float(score)
            self.best_epoch = epoch

        if (
            self.reference_score is None
            or score
            < self.reference_score - self.min_delta
        ):
            self.reference_score = float(score)
            self.counter = 0

        else:
            self.counter += 1

        self.last_epoch = epoch

        self.should_stop = (
            self.counter >= self.patience
        )

        return self.should_stop

    def restore_best(
        self,
        model: nn.Module,
    ) -> None:
        """Restore the lowest-loss model checkpoint."""

        if self.best_state is None:
            raise RuntimeError(
                "No best checkpoint is available."
            )

        model.load_state_dict(
            self.best_state,
            strict=True,
        )

        model.eval()


def build_early_stopping() -> AutoencoderEarlyStopping:
    """Create the configured autoencoder stopping controller."""

    settings = load_config()["modeling"]["autoencoder"][
        "early_stopping"
    ]

    if settings["monitor"] != "validation_loss":
        raise ValueError(
            "Autoencoder must monitor validation loss."
        )

    if settings["mode"] != "min":
        raise ValueError(
            "Validation loss requires minimization mode."
        )

    return AutoencoderEarlyStopping(
        patience=settings["patience"],
        min_delta=settings["min_delta"],
    )