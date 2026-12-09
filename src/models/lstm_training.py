"""Training and evaluation engine for LSTM purchase timing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader

from src.models.ann_training import (
    calculate_average_loss,
    validate_gradients,
    validate_optimizer_settings,
    validate_parameters,
)
from src.models.lstm_batching import LSTMBatch
from src.models.lstm_dataset import LSTMDataset
from src.models.regression_metrics import evaluate_regression
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class LSTMValidationResult:
    """Store validation loss, predictions and regression metrics."""

    loss: float
    targets: np.ndarray
    predictions: np.ndarray
    customer_ids: tuple[int, ...]
    metrics: dict[str, float]


@dataclass
class LSTMEpochResult:
    """Store training and validation results for one epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    metrics: dict[str, float]


def build_optimizer(model: nn.Module) -> Optimizer:
    """Create the configured LSTM Adam optimizer."""

    settings = load_config()["modeling"]["lstm"]

    if settings["optimizer"] != "adam":
        raise ValueError("Unsupported LSTM optimizer.")

    learning_rate = settings["learning_rate"]
    weight_decay = settings["weight_decay"]

    validate_optimizer_settings(
        learning_rate,
        weight_decay,
    )

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise ValueError(
            "Model has no trainable parameters."
        )

    return Adam(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def build_loss_function() -> nn.Module:
    """Create the configured Smooth L1 regression loss."""

    settings = load_config()["modeling"]["lstm"]

    if settings["loss"] != "smooth_l1":
        raise ValueError("Unsupported LSTM loss function.")

    return nn.SmoothL1Loss(
        beta=1.0,
        reduction="mean",
    )


def validate_batch(
    batch: LSTMBatch,
    horizon: int,
) -> None:
    """Validate LSTM batch dimensions and timing targets."""

    if not isinstance(batch, LSTMBatch):
        raise TypeError("Expected an LSTMBatch.")

    features = batch.features
    lengths = batch.lengths
    targets = batch.targets

    if features.ndim != 3:
        raise ValueError(
            "Features must be three-dimensional."
        )

    if lengths.ndim != 1 or targets.ndim != 1:
        raise ValueError(
            "Lengths and targets must be one-dimensional."
        )

    size = features.shape[0]

    if (
        size == 0
        or features.shape[1] == 0
        or features.shape[2] == 0
        or len(lengths) != size
        or len(targets) != size
        or len(batch.customer_ids) != size
    ):
        raise ValueError("Invalid LSTM batch dimensions.")

    if len(set(batch.customer_ids)) != size:
        raise ValueError("Duplicate customers in batch.")

    if (
        features.dtype != torch.float32
        or targets.dtype != torch.float32
    ):
        raise ValueError(
            "Features and targets must use float32."
        )

    if lengths.dtype != torch.long:
        raise ValueError(
            "Sequence lengths must use torch.long."
        )

    if any(
        tensor.device.type != "cpu"
        for tensor in (features, lengths, targets)
    ):
        raise ValueError("Batch tensors must use CPU.")

    if (
        not torch.isfinite(features).all()
        or not torch.isfinite(targets).all()
    ):
        raise ValueError(
            "Batch contains nonfinite values."
        )

    if (
        torch.any(lengths < 1)
        or torch.any(lengths > features.shape[1])
    ):
        raise ValueError("Invalid sequence lengths.")

    if (
        torch.any(targets < 0)
        or torch.any(targets >= horizon)
    ):
        raise ValueError(
            "Targets outside purchase timing horizon."
        )


def validate_predictions(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    horizon: int,
) -> None:
    """Validate bounded regression predictions."""

    if predictions.shape != targets.shape:
        raise ValueError(
            "Prediction and target shapes do not match."
        )

    if predictions.dtype != torch.float32:
        raise ValueError(
            "Predictions must use float32."
        )

    if not torch.isfinite(predictions).all():
        raise FloatingPointError(
            "Model produced nonfinite predictions."
        )

    if (
        torch.any(predictions < 0)
        or torch.any(predictions > horizon)
    ):
        raise ValueError(
            "Predictions outside purchase timing horizon."
        )


def validate_loss(loss: torch.Tensor) -> None:
    """Reject invalid scalar loss values."""

    if (
        loss.ndim != 0
        or not torch.isfinite(loss)
        or loss.item() < 0
    ):
        raise FloatingPointError("Invalid LSTM loss.")


def validate_loader(loader: DataLoader) -> None:
    """Validate the expected customer dataset."""

    if not isinstance(loader.dataset, LSTMDataset):
        raise TypeError(
            "Loader must contain an LSTMDataset."
        )

    if len(loader.dataset) == 0:
        raise ValueError("Loader dataset is empty.")


def register_customers(
    batch: LSTMBatch,
    expected: set[int],
    seen: set[int],
) -> None:
    """Reject unknown or repeated customer identifiers."""

    current = set(batch.customer_ids)

    if not current.issubset(expected):
        raise RuntimeError(
            "Unexpected customer in batch."
        )

    if not current.isdisjoint(seen):
        raise RuntimeError(
            "Customer processed more than once."
        )

    seen.update(current)


def validate_customer_coverage(
    observed: set[int],
    expected: set[int],
) -> None:
    """Verify that all expected customers were processed."""

    if observed != expected:
        raise RuntimeError(
            "Customer coverage mismatch."
        )


def validate_batch_alignment(
    batch: LSTMBatch,
    expected_targets: dict[int, float],
) -> None:
    """Verify that each target matches its customer."""

    expected = torch.tensor(
        [
            expected_targets[customer_id]
            for customer_id in batch.customer_ids
        ],
        dtype=torch.float32,
    )

    if not torch.equal(batch.targets, expected):
        raise RuntimeError(
            "Customer target alignment mismatch."
        )


def get_expected_targets(
    dataset: LSTMDataset,
) -> dict[int, float]:
    """Build the expected customer-target lookup."""

    return dict(
        zip(
            dataset.customer_ids,
            dataset.targets.tolist(),
        )
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train the LSTM for one complete customer epoch."""

    validate_loader(loader)

    horizon = load_config()["features"][
        "churn_window_days"
    ]

    expected_targets = get_expected_targets(
        loader.dataset
    )

    expected_ids = set(expected_targets)

    seen_ids: set[int] = set()

    model.train()

    validate_parameters(model)

    total_loss = 0.0
    total_samples = 0

    for batch in loader:

        validate_batch(batch, horizon)

        register_customers(
            batch,
            expected_ids,
            seen_ids,
        )

        validate_batch_alignment(
            batch,
            expected_targets,
        )

        features = batch.features.to(device)
        targets = batch.targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(
            features,
            batch.lengths,
        )

        validate_predictions(
            predictions,
            targets,
            horizon,
        )

        loss = criterion(
            predictions,
            targets,
        )

        validate_loss(loss)

        loss.backward()

        validate_gradients(model)

        optimizer.step()

        validate_parameters(model)

        total_loss += (
            loss.item() * batch.batch_size
        )

        total_samples += batch.batch_size

    validate_customer_coverage(
        seen_ids,
        expected_ids,
    )

    return calculate_average_loss(
        total_loss,
        total_samples,
        len(loader.dataset),
    )


def evaluate_lstm(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> LSTMValidationResult:
    """Evaluate purchase timing without parameter updates."""

    validate_loader(loader)

    horizon = load_config()["features"][
        "churn_window_days"
    ]

    expected_targets = get_expected_targets(
        loader.dataset
    )

    expected_ids = set(expected_targets)

    seen_ids: set[int] = set()

    model.eval()

    validate_parameters(model)

    total_loss = 0.0
    total_samples = 0

    prediction_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []

    customer_ids: list[int] = []

    with torch.inference_mode():

        for batch in loader:

            validate_batch(batch, horizon)

            register_customers(
                batch,
                expected_ids,
                seen_ids,
            )

            validate_batch_alignment(
                batch,
                expected_targets,
            )

            features = batch.features.to(device)
            targets = batch.targets.to(device)

            predictions = model(
                features,
                batch.lengths,
            )

            validate_predictions(
                predictions,
                targets,
                horizon,
            )

            loss = criterion(
                predictions,
                targets,
            )

            validate_loss(loss)

            prediction_batches.append(
                predictions.cpu().numpy()
            )

            target_batches.append(
                targets.cpu().numpy()
            )

            customer_ids.extend(
                batch.customer_ids
            )

            total_loss += (
                loss.item() * batch.batch_size
            )

            total_samples += batch.batch_size

    validate_customer_coverage(
        seen_ids,
        expected_ids,
    )

    average_loss = calculate_average_loss(
        total_loss,
        total_samples,
        len(loader.dataset),
    )

    all_predictions = np.concatenate(
        prediction_batches
    )

    all_targets = np.concatenate(
        target_batches
    )

    metrics = evaluate_regression(
        all_targets,
        all_predictions,
    )

    return LSTMValidationResult(
        loss=average_loss,
        targets=all_targets,
        predictions=all_predictions,
        customer_ids=tuple(customer_ids),
        metrics=metrics,
    )


def run_training_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> LSTMEpochResult:
    """Run one complete training and validation cycle."""

    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch <= 0
    ):
        raise ValueError(
            "Epoch must be a positive integer."
        )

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

    training_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device,
    )

    validation = evaluate_lstm(
        model,
        validation_loader,
        criterion,
        device,
    )

    logger.info(
        "LSTM epoch %d | train_loss=%.6f | "
        "val_loss=%.6f | mae=%.6f | "
        "rmse=%.6f | r2=%.6f",
        epoch,
        training_loss,
        validation.loss,
        validation.metrics["mae"],
        validation.metrics["rmse"],
        validation.metrics["r2"],
    )

    return LSTMEpochResult(
        epoch=epoch,
        training_loss=training_loss,
        validation_loss=validation.loss,
        metrics=validation.metrics,
    )


def epoch_to_record(
    result: LSTMEpochResult,
) -> dict[str, Any]:
    """Convert epoch results into a structured record."""

    return {
        "epoch": result.epoch,
        "training_loss": result.training_loss,
        "validation_loss": result.validation_loss,
        **result.metrics,
    }