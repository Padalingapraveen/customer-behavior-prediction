"""Training and evaluation engine for customer autoencoder."""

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
from src.models.autoencoder_batching import (
    AutoencoderBatch,
    AutoencoderDataset,
    validate_autoencoder_partition,
)
from src.models.autoencoder_preprocessing import AutoencoderPartition
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class AutoencoderValidationResult:
    """Store reconstruction results and customer-level errors."""

    loss: float
    customer_ids: tuple[int, ...]
    reconstruction_errors: np.ndarray
    feature_errors: np.ndarray
    metrics: dict[str, float]


@dataclass
class AutoencoderEpochResult:
    """Store results from one complete training epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    metrics: dict[str, float]


def build_optimizer(model: nn.Module) -> Optimizer:
    """Create the configured autoencoder Adam optimizer."""

    settings = load_config()["modeling"]["autoencoder"]

    if settings["optimizer"] != "adam":
        raise ValueError("Unsupported autoencoder optimizer.")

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
        raise ValueError("Model has no trainable parameters.")

    return Adam(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def build_loss_function() -> nn.Module:
    """Create the configured mean squared reconstruction loss."""

    settings = load_config()["modeling"]["autoencoder"]

    if settings["loss"] != "mse":
        raise ValueError("Unsupported autoencoder loss.")

    return nn.MSELoss(reduction="mean")


def validate_loader(loader: DataLoader) -> None:
    """Validate the expected autoencoder dataset."""

    if not isinstance(loader.dataset, AutoencoderDataset):
        raise TypeError(
            "Loader must contain an AutoencoderDataset."
        )

    validate_autoencoder_partition(
        AutoencoderPartition(
            features=loader.dataset.features,
            customer_ids=loader.dataset.customer_ids,
        )
    )


def validate_batch(batch: AutoencoderBatch) -> None:
    """Validate customer features and identifiers."""

    if not isinstance(batch, AutoencoderBatch):
        raise TypeError("Expected AutoencoderBatch.")

    validate_autoencoder_partition(
        AutoencoderPartition(
            features=batch.features,
            customer_ids=batch.customer_ids,
        )
    )


def validate_reconstruction(
    reconstructed: torch.Tensor,
    features: torch.Tensor,
) -> None:
    """Validate reconstructed feature dimensions and values."""

    if not isinstance(reconstructed, torch.Tensor):
        raise TypeError("Reconstruction must be a tensor.")

    if reconstructed.shape != features.shape:
        raise ValueError("Reconstruction shape mismatch.")

    if reconstructed.dtype != torch.float32:
        raise ValueError("Reconstruction must use float32.")

    if reconstructed.device != features.device:
        raise ValueError("Reconstruction device mismatch.")

    if not torch.isfinite(reconstructed).all().item():
        raise FloatingPointError(
            "Non-finite reconstructed features."
        )


def validate_loss(loss: torch.Tensor) -> None:
    """Reject invalid reconstruction loss values."""

    if (
        loss.ndim != 0
        or not torch.isfinite(loss).item()
        or loss.item() < 0
    ):
        raise FloatingPointError(
            "Invalid autoencoder reconstruction loss."
        )


def get_expected_features(
    dataset: AutoencoderDataset,
) -> dict[int, torch.Tensor]:
    """Build a customer-to-feature alignment lookup."""

    return {
        customer_id: dataset.features[index]
        for index, customer_id in enumerate(
            dataset.customer_ids
        )
    }


def register_batch(
    batch: AutoencoderBatch,
    expected: dict[int, torch.Tensor],
    seen: set[int],
) -> None:
    """Verify customer coverage and exact feature alignment."""

    validate_batch(batch)

    current = set(batch.customer_ids)

    if not current.issubset(expected):
        raise RuntimeError("Unexpected customer in batch.")

    if not current.isdisjoint(seen):
        raise RuntimeError("Customer processed more than once.")

    expected_features = torch.stack(
        [
            expected[customer_id]
            for customer_id in batch.customer_ids
        ]
    )

    if not torch.equal(
        batch.features,
        expected_features,
    ):
        raise RuntimeError(
            "Customer feature alignment mismatch."
        )

    seen.update(current)


def validate_customer_coverage(
    observed: set[int],
    expected: set[int],
) -> None:
    """Ensure every expected customer was processed exactly once."""

    if observed != expected:
        raise RuntimeError("Customer coverage mismatch.")


def calculate_reconstruction_errors(
    features: torch.Tensor,
    reconstructed: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate customer and individual feature squared errors."""

    validate_reconstruction(
        reconstructed,
        features,
    )

    if features.ndim != 2 or features.numel() == 0:
        raise ValueError("Invalid reconstruction input dimensions.")

    if not torch.isfinite(features).all().item():
        raise ValueError("Non-finite original features.")

    squared_errors = (
        reconstructed.detach().double()
        - features.detach().double()
    ).square()

    customer_errors = squared_errors.mean(dim=1)

    if not torch.isfinite(squared_errors).all().item():
        raise FloatingPointError(
            "Non-finite reconstruction errors."
        )

    return (
        customer_errors.cpu().numpy(),
        squared_errors.cpu().numpy(),
    )


def summarize_reconstruction_errors(
    errors: np.ndarray,
) -> dict[str, float]:
    """Summarize customer reconstruction error distribution."""

    values = np.asarray(errors, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "Expected non-empty one-dimensional errors."
        )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite reconstruction errors.")

    if np.any(values < 0):
        raise ValueError("Reconstruction errors cannot be negative.")

    return {
        "mean_error": float(np.mean(values)),
        "median_error": float(np.median(values)),
        "std_error": float(np.std(values)),
        "min_error": float(np.min(values)),
        "max_error": float(np.max(values)),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train the autoencoder for one complete customer epoch."""

    validate_loader(loader)

    expected = get_expected_features(loader.dataset)

    seen: set[int] = set()

    model.train()

    validate_parameters(model)

    total_loss = 0.0
    total_samples = 0

    for batch in loader:

        register_batch(
            batch,
            expected,
            seen,
        )

        features = batch.features.to(device)

        optimizer.zero_grad(set_to_none=True)

        reconstructed = model(features)

        validate_reconstruction(
            reconstructed,
            features,
        )

        loss = criterion(
            reconstructed,
            features,
        )

        validate_loss(loss)

        loss.backward()

        validate_gradients(model)

        optimizer.step()

        validate_parameters(model)

        total_loss += loss.item() * batch.batch_size

        total_samples += batch.batch_size

    validate_customer_coverage(
        seen,
        set(expected),
    )

    return calculate_average_loss(
        total_loss,
        total_samples,
        len(loader.dataset),
    )


def evaluate_autoencoder(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> AutoencoderValidationResult:
    """Evaluate reconstruction without updating model parameters."""

    validate_loader(loader)

    expected = get_expected_features(loader.dataset)

    seen: set[int] = set()

    model.eval()

    validate_parameters(model)

    total_loss = 0.0
    total_samples = 0

    customer_ids: list[int] = []

    error_batches: list[np.ndarray] = []

    feature_error_batches: list[np.ndarray] = []

    with torch.inference_mode():

        for batch in loader:

            register_batch(
                batch,
                expected,
                seen,
            )

            features = batch.features.to(device)

            reconstructed = model(features)

            validate_reconstruction(
                reconstructed,
                features,
            )

            loss = criterion(
                reconstructed,
                features,
            )

            validate_loss(loss)

            errors, feature_errors = (
                calculate_reconstruction_errors(
                    features,
                    reconstructed,
                )
            )

            customer_ids.extend(batch.customer_ids)

            error_batches.append(errors)

            feature_error_batches.append(feature_errors)

            total_loss += loss.item() * batch.batch_size

            total_samples += batch.batch_size

    validate_customer_coverage(
        seen,
        set(expected),
    )

    average_loss = calculate_average_loss(
        total_loss,
        total_samples,
        len(loader.dataset),
    )

    all_errors = np.concatenate(error_batches)

    all_feature_errors = np.concatenate(
        feature_error_batches,
        axis=0,
    )

    metrics = summarize_reconstruction_errors(
        all_errors
    )

    if not np.isclose(
        average_loss,
        metrics["mean_error"],
        rtol=1e-5,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Reconstruction loss and customer errors disagree."
        )

    return AutoencoderValidationResult(
        loss=average_loss,
        customer_ids=tuple(customer_ids),
        reconstruction_errors=all_errors,
        feature_errors=all_feature_errors,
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
) -> AutoencoderEpochResult:
    """Run one complete reconstruction training cycle."""

    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch <= 0
    ):
        raise ValueError("Epoch must be a positive integer.")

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

    validation = evaluate_autoencoder(
        model,
        validation_loader,
        criterion,
        device,
    )

    logger.info(
        "Autoencoder epoch %d | train_loss=%.6f | "
        "val_loss=%.6f | median_error=%.6f | "
        "max_error=%.6f",
        epoch,
        training_loss,
        validation.loss,
        validation.metrics["median_error"],
        validation.metrics["max_error"],
    )

    return AutoencoderEpochResult(
        epoch=epoch,
        training_loss=training_loss,
        validation_loss=validation.loss,
        metrics=validation.metrics,
    )


def epoch_to_record(
    result: AutoencoderEpochResult,
) -> dict[str, Any]:
    """Convert epoch results into a structured history record."""

    return {
        "epoch": result.epoch,
        "training_loss": result.training_loss,
        "validation_loss": result.validation_loss,
        **result.metrics,
    }