"""Visualize reconstruction learning and validation anomaly scores."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.models.autoencoder_scoring import AutoencoderScoringResult, validate_threshold


def validate_training_history(history: pd.DataFrame, best_epoch: int) -> None:
    """Validate consecutive epochs and the restored minimum loss."""
    required = {"epoch", "training_loss", "validation_loss", "best_validation_loss", "patience_counter"}
    if not isinstance(history, pd.DataFrame) or history.empty or history.columns.duplicated().any() or not required.issubset(history.columns):
        raise ValueError("Invalid training history.")
    if not np.array_equal(history.epoch, np.arange(1, len(history) + 1)):
        raise ValueError("Invalid epoch sequence.")
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, (int, np.integer)) or not 1 <= best_epoch <= len(history):
        raise ValueError("Invalid best epoch.")
    values = history[list(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid history values.")
    losses = history.validation_loss.to_numpy(dtype=float)
    if not np.allclose(history.best_validation_loss, np.minimum.accumulate(losses), rtol=1e-7, atol=1e-8) or not np.isclose(losses[best_epoch - 1], losses.min(), rtol=1e-7, atol=1e-8):
        raise ValueError("Best checkpoint mismatch.")


def plot_autoencoder_learning_curves(history: pd.DataFrame, best_epoch: int) -> Figure:
    """Plot training and validation MSE and patience history."""
    validate_training_history(history, best_epoch)
    figure = Figure(figsize=(10, 7), layout="constrained")
    loss, patience = figure.subplots(2, 1)
    loss.plot(history.epoch, history.training_loss, label="Training")
    loss.plot(history.epoch, history.validation_loss, label="Validation")
    loss.axvline(best_epoch, linestyle="--", label="Best epoch")
    loss.set(xlabel="Epoch", ylabel="MSE", title="Autoencoder learning curves")
    loss.legend()
    patience.plot(history.epoch, history.patience_counter)
    patience.set(xlabel="Epoch", ylabel="Patience counter")
    return figure


def plot_reconstruction_error_distribution(scoring: AutoencoderScoringResult) -> Figure:
    """Plot validation error histogram and calibrated threshold."""
    validate_threshold(scoring.threshold)
    errors = scoring.scores.reconstruction_error.to_numpy(dtype=float)
    flags = scoring.scores.is_anomaly.to_numpy()
    threshold = scoring.threshold.value
    if not errors.size or not np.isfinite(errors).all() or (errors < 0).any() or not np.array_equal(flags, errors > threshold):
        raise ValueError("Invalid anomaly scores.")
    figure = Figure(figsize=(10, 7), layout="constrained")
    ax, zoom = figure.subplots(2, 1)
    for panel in (ax, zoom):
        panel.hist(errors, bins=40, color="#4477aa")
        panel.axvline(threshold, color="#bb4433", linestyle="--", label="Validation threshold")
        panel.set(xlabel="Reconstruction MSE", ylabel="Customers")
        panel.legend()
    ax.set_title("Validation reconstruction error distribution")
    zoom.set_title("Central distribution (zoom)")
    zoom.set_xlim(0, max(threshold * 1.5, 1e-9))
    return figure
