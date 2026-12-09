
"""Training and validation engine for customer churn ANN."""

from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader

from src.models.ann_batching import SafeBatchSampler
from src.models.metrics import evaluate_classification
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EpochResult:
    """Store training and validation results for one epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    metrics: dict[str, float | int]


@dataclass
class ValidationResult:
    """Store validation loss, probabilities and metrics."""

    loss: float
    labels: np.ndarray
    probabilities: np.ndarray
    metrics: dict[str, float | int]


def validate_optimizer_settings(
    learning_rate: float,
    weight_decay: float,
) -> None:
    """Validate optimizer hyperparameters."""

    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "Learning rate must be positive and finite"
        )

    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not isfinite(weight_decay)
        or weight_decay < 0
    ):
        raise ValueError(
            "Weight decay must be non-negative and finite"
        )


def build_optimizer(model: nn.Module) -> Optimizer:
    """Create the configured Adam optimizer."""

    config = load_config()
    settings = config["modeling"]["ann"]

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
            "Model has no trainable parameters"
        )

    return Adam(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def build_loss_function() -> nn.Module:
    """Create a numerically stable binary classification loss."""

    return nn.BCEWithLogitsLoss(
        reduction="mean"
    )


def validate_batch(
    features: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """Validate a batch before model execution."""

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
        or len(features) != len(labels)
    ):
        raise ValueError(
            "Invalid batch dimensions"
        )

    if (
        features.dtype != torch.float32
        or labels.dtype != torch.float32
    ):
        raise ValueError(
            "Batch tensors must use float32"
        )

    if (
        not torch.isfinite(features).all()
        or not torch.isfinite(labels).all()
    ):
        raise ValueError(
            "Batch contains non-finite values"
        )

    if not (
        (labels == 0) | (labels == 1)
    ).all():
        raise ValueError(
            "Batch labels must be binary"
        )


def validate_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """Validate model outputs against the expected labels."""

    if logits.shape != labels.shape:
        raise ValueError(
            "Logit and label shapes do not match"
        )

    if not torch.isfinite(logits).all():
        raise FloatingPointError(
            "Model produced non-finite logits"
        )


def validate_gradients(model: nn.Module) -> None:
    """Reject missing or non-finite trainable gradients."""

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.grad is None:
            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(
                f"Non-finite gradient: {name}"
            )


def validate_parameters(model: nn.Module) -> None:
    """Ensure optimizer updates preserve finite parameters."""

    for name, parameter in model.named_parameters():

        if not torch.isfinite(parameter).all():
            raise FloatingPointError(
                f"Non-finite model parameter: {name}"
            )


def calculate_average_loss(
    total_loss: float,
    total_samples: int,
    expected_samples: int,
) -> float:
    """Calculate sample-weighted loss after coverage validation."""

    if total_samples <= 0:
        raise ValueError(
            "No samples were processed"
        )

    if total_samples != expected_samples:
        raise RuntimeError(
            "Customer coverage mismatch: "
            f"expected {expected_samples}, "
            f"processed {total_samples}"
        )

    average_loss = total_loss / total_samples

    if (
        not isfinite(average_loss)
        or average_loss < 0
    ):
        raise FloatingPointError(
            "Invalid average loss"
        )

    return average_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train the ANN for one complete customer epoch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, labels in loader:

        validate_batch(features, labels)

        if len(labels) < 2:
            raise ValueError(
                "Training batches require at least two samples"
            )

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)

        validate_logits(logits, labels)

        loss = criterion(logits, labels)

        if (
            loss.ndim != 0
            or not torch.isfinite(loss)
            or loss.item() < 0
        ):
            raise FloatingPointError(
                "Invalid training loss"
            )

        loss.backward()

        validate_gradients(model)

        optimizer.step()

        validate_parameters(model)

        batch_size = len(labels)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return calculate_average_loss(
        total_loss,
        total_samples,
        len(loader.dataset),
    )


def evaluate_ann(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> ValidationResult:
    """Evaluate the ANN without updating model parameters."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    probability_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []

    with torch.inference_mode():

        for features, labels in loader:

            validate_batch(features, labels)

            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)

            validate_logits(logits, labels)

            loss = criterion(logits, labels)

            if (
                loss.ndim != 0
                or not torch.isfinite(loss)
                or loss.item() < 0
            ):
                raise FloatingPointError(
                    "Invalid validation loss"
                )

            probabilities = torch.sigmoid(logits)

            probability_batches.append(
                probabilities.cpu().numpy()
            )

            label_batches.append(
                labels.cpu().numpy()
            )

            batch_size = len(labels)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

    average_loss = calculate_average_loss(
        total_loss,
        total_samples,
        len(loader.dataset),
    )

    all_probabilities = np.concatenate(
        probability_batches
    )

    all_labels = np.concatenate(
        label_batches
    ).astype(int)

    metrics = evaluate_classification(
        all_labels,
        all_probabilities,
        threshold=threshold,
    )

    return ValidationResult(
        loss=average_loss,
        labels=all_labels,
        probabilities=all_probabilities,
        metrics=metrics,
    )


def run_training_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    sampler: SafeBatchSampler,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> EpochResult:
    """Run one reproducible training and validation cycle."""

    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch <= 0
    ):
        raise ValueError(
            "Epoch must be a positive integer"
        )

    config = load_config()

    threshold = config["modeling"][
        "classification"
    ]["probability_threshold"]

    sampler.set_epoch(epoch - 1)

    training_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device,
    )

    validation = evaluate_ann(
        model,
        validation_loader,
        criterion,
        device,
        threshold=threshold,
    )

    logger.info(
        "ANN epoch %d | train_loss=%.6f | "
        "val_loss=%.6f | roc_auc=%.6f | "
        "recall=%.6f | f1=%.6f",
        epoch,
        training_loss,
        validation.loss,
        validation.metrics["roc_auc"],
        validation.metrics["recall"],
        validation.metrics["f1_score"],
    )

    return EpochResult(
        epoch=epoch,
        training_loss=training_loss,
        validation_loss=validation.loss,
        metrics=validation.metrics,
    )


def epoch_to_record(
    result: EpochResult,
) -> dict[str, Any]:
    """Convert epoch results into a structured history record."""

    return {
        "epoch": result.epoch,
        "training_loss": result.training_loss,
        "validation_loss": result.validation_loss,
        **result.metrics,
    }
