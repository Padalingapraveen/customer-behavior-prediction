
"""Multi-epoch LSTM training with best-model restoration."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.lstm_early_stopping import (
    LSTMEarlyStopping,
    build_early_stopping,
)
from src.models.lstm_training import (
    LSTMValidationResult,
    build_loss_function,
    build_optimizer,
    epoch_to_record,
    evaluate_lstm,
    run_training_epoch,
    validate_loader,
)
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class LSTMTrainingResult:
    """Store restored model and complete training results."""

    model: nn.Module
    history: pd.DataFrame
    validation: LSTMValidationResult

    best_epoch: int
    best_score: float
    epochs_completed: int

    stopped_early: bool
    training_seconds: float


def validate_max_epochs(max_epochs: int) -> None:
    """Validate the maximum training epoch count."""

    if (
        isinstance(max_epochs, bool)
        or not isinstance(max_epochs, int)
        or max_epochs <= 0
    ):
        raise ValueError(
            "Maximum epochs must be a positive integer."
        )


def fit_lstm(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    max_epochs: int | None = None,
    early_stopping: LSTMEarlyStopping | None = None,
) -> LSTMTrainingResult:
    """Train an LSTM and restore its lowest-MAE checkpoint."""

    settings = load_config()["modeling"]["lstm"]

    if max_epochs is None:
        max_epochs = settings["max_epochs"]

    validate_max_epochs(max_epochs)

    validate_loader(train_loader)
    validate_loader(validation_loader)

    if not set(
        train_loader.dataset.customer_ids
    ).isdisjoint(
        validation_loader.dataset.customer_ids
    ):
        raise ValueError(
            "Training and validation customers overlap."
        )

    if len(validation_loader.dataset) < 2:
        raise ValueError(
            "Validation requires at least two customers."
        )

    if early_stopping is None:
        early_stopping = build_early_stopping()

    if early_stopping.last_epoch != 0:
        raise ValueError(
            "Early stopping controller must be unused."
        )

    model = model.to(device)

    optimizer = build_optimizer(model)
    criterion = build_loss_function()

    records = []

    started = perf_counter()

    logger.info(
        "Starting LSTM training | max_epochs=%d | "
        "patience=%d | min_delta=%.6f",
        max_epochs,
        early_stopping.patience,
        early_stopping.min_delta,
    )

    for epoch in range(1, max_epochs + 1):

        result = run_training_epoch(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )

        score = float(result.metrics["mae"])

        should_stop = early_stopping.update(
            score=score,
            model=model,
            epoch=epoch,
        )

        record = epoch_to_record(result)

        record["best_mae"] = (
            early_stopping.best_score
        )

        record["best_epoch"] = (
            early_stopping.best_epoch
        )

        record["patience_counter"] = (
            early_stopping.counter
        )

        record["is_best_epoch"] = (
            epoch == early_stopping.best_epoch
        )

        records.append(record)

        if should_stop:

            logger.info(
                "LSTM early stopping triggered at epoch %d",
                epoch,
            )

            break

    history = pd.DataFrame(records)

    early_stopping.restore_best(model)

    validation = evaluate_lstm(
        model=model,
        loader=validation_loader,
        criterion=criterion,
        device=device,
    )

    best_score = early_stopping.best_score

    if best_score is None:
        raise RuntimeError(
            "Best validation MAE is unavailable."
        )

    best_record = history.loc[
        history["epoch"] == early_stopping.best_epoch
    ].iloc[0]

    for metric in ("mae", "rmse", "r2"):

        if not np.isclose(
            validation.metrics[metric],
            best_record[metric],
            rtol=1e-7,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Restored {metric} does not match "
                "the best checkpoint."
            )

    if not np.isclose(
        validation.loss,
        best_record["validation_loss"],
        rtol=1e-7,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Restored validation loss does not match "
            "the best checkpoint."
        )

    if not np.isclose(
        validation.metrics["mae"],
        best_score,
        rtol=1e-7,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Restored MAE does not match the best score."
        )

    training_seconds = perf_counter() - started

    logger.info(
        "LSTM training completed | epochs=%d | "
        "best_epoch=%d | best_mae=%.6f | "
        "seconds=%.3f",
        len(history),
        early_stopping.best_epoch,
        best_score,
        training_seconds,
    )

    return LSTMTrainingResult(
        model=model,
        history=history,
        validation=validation,
        best_epoch=early_stopping.best_epoch,
        best_score=best_score,
        epochs_completed=len(history),
        stopped_early=(
            early_stopping.should_stop
            and len(history) < max_epochs
        ),
        training_seconds=training_seconds,
    )
