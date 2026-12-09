
"""Early stopping and best-model restoration for ANN training."""

from math import isfinite

import torch
from torch import nn

from src.utils.config import load_config


class EarlyStopping:
    """Monitor validation ROC-AUC and preserve the best model."""

    def __init__(
        self,
        patience: int,
        min_delta: float,
    ) -> None:

        if (
            isinstance(patience, bool)
            or not isinstance(patience, int)
            or patience <= 0
        ):
            raise ValueError(
                "Patience must be a positive integer"
            )

        if (
            isinstance(min_delta, bool)
            or not isinstance(min_delta, (int, float))
            or not isfinite(min_delta)
            or not 0 <= min_delta < 1
        ):
            raise ValueError(
                "Minimum delta must be finite and in [0, 1)"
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
        """Update checkpoint and patience state."""

        if self.should_stop:
            raise RuntimeError(
                "Early stopping has already triggered"
            )

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError(
                "ROC-AUC must be finite and in [0, 1]"
            )

        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch != self.last_epoch + 1
        ):
            raise ValueError(
                "Epochs must be consecutive positive integers"
            )

        # Preserve the actual highest-scoring model.
        if (
            self.best_score is None
            or score > self.best_score
        ):

            state = {
                name: value.detach().cpu().clone()
                for name, value
                in model.state_dict().items()
            }

            if not all(
                torch.isfinite(value).all()
                for value in state.values()
            ):
                raise FloatingPointError(
                    "Checkpoint contains non-finite values"
                )

            self.best_state = state
            self.best_score = float(score)
            self.best_epoch = epoch

        # Reset patience only for meaningful improvement.
        if (
            self.reference_score is None
            or score > (
                self.reference_score + self.min_delta
            )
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
        """Restore the best model parameters and buffers."""

        if self.best_state is None:
            raise RuntimeError(
                "No best checkpoint is available"
            )

        model.load_state_dict(
            self.best_state,
            strict=True,
        )

        model.eval()


def build_early_stopping() -> EarlyStopping:
    """Create early stopping from project configuration."""

    config = load_config()

    settings = config["modeling"]["ann"][
        "early_stopping"
    ]

    if settings["monitor"] != "roc_auc":
        raise ValueError(
            "ANN early stopping must monitor ROC-AUC"
        )

    if settings["mode"] != "max":
        raise ValueError(
            "ROC-AUC requires maximization mode"
        )

    return EarlyStopping(
        patience=settings["patience"],
        min_delta=settings["min_delta"],
    )
