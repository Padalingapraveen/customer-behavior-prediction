
"""Generate LSTM purchase timing learning curves."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.utils.config import load_config


def validate_training_history(
    history: pd.DataFrame,
    best_epoch: int,
) -> None:
    """Validate LSTM epoch history before plotting."""

    if not isinstance(history, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if history.empty or history.columns.duplicated().any():
        raise ValueError("Invalid training history.")

    required = {
        "epoch",
        "training_loss",
        "validation_loss",
        "mae",
        "rmse",
        "r2",
        "best_mae",
        "patience_counter",
    }

    if not required.issubset(history.columns):
        raise ValueError("Missing training history columns.")

    if not np.array_equal(
        history["epoch"].to_numpy(),
        np.arange(1, len(history) + 1),
    ):
        raise ValueError("Invalid epoch sequence.")

    if (
        isinstance(best_epoch, (bool, np.bool_))
        or not isinstance(best_epoch, (int, np.integer))
        or not 1 <= best_epoch <= len(history)
    ):
        raise ValueError("Invalid best epoch.")

    for name in required - {"epoch"}:
        values = history[name].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite history values: {name}")

        if name != "r2" and (values < 0).any():
            raise ValueError(f"Negative history values: {name}")

        if name == "r2" and (values > 1).any():
            raise ValueError("Invalid R2 history.")

    counters = history["patience_counter"].to_numpy()

    if not np.equal(counters, np.floor(counters)).all():
        raise ValueError("Invalid patience counters.")

    mae = history["mae"].to_numpy(dtype=float)

    np.testing.assert_allclose(
        history["best_mae"].to_numpy(dtype=float),
        np.minimum.accumulate(mae),
        rtol=1e-7,
        atol=1e-8,
    )

    if not np.isclose(
        mae[best_epoch - 1],
        mae.min(),
        rtol=1e-7,
        atol=1e-8,
    ):
        raise ValueError("Best epoch does not match minimum MAE.")


def plot_lstm_learning_curves(
    history: pd.DataFrame,
    best_epoch: int,
) -> Figure:
    """Create four report-ready LSTM training panels."""

    validate_training_history(history, best_epoch)

    patience = load_config()["modeling"]["lstm"][
        "early_stopping"
    ]["patience"]

    epochs = history["epoch"].to_numpy()

    figure = Figure(
        figsize=(13, 9),
        facecolor="white",
        layout="constrained",
    )

    axes = figure.subplots(2, 2)

    loss_ax, mae_ax, rmse_ax, patience_ax = axes.flat

    blue = "#2563EB"
    teal = "#0D9488"
    green = "#15803D"
    orange = "#D97706"

    loss_ax.plot(
        epochs,
        history["training_loss"],
        color=blue,
        label="Training loss",
    )

    loss_ax.plot(
        epochs,
        history["validation_loss"],
        color=teal,
        label="Validation loss",
    )

    loss_ax.set_title("A. Training and validation loss")
    loss_ax.set_ylabel("Smooth L1 loss")

    mae_ax.plot(
        epochs,
        history["mae"],
        color=blue,
        label="Validation MAE",
    )

    mae_ax.plot(
        epochs,
        history["best_mae"],
        color=teal,
        linestyle="--",
        label="Best MAE",
    )

    mae_ax.set_title("B. Validation MAE")
    mae_ax.set_ylabel("Days")

    rmse_ax.plot(
        epochs,
        history["rmse"],
        color=teal,
        label="Validation RMSE",
    )

    rmse_ax.set_title("C. Validation RMSE")
    rmse_ax.set_ylabel("Days")

    patience_ax.bar(
        epochs,
        history["patience_counter"],
        color=blue,
        alpha=0.75,
        label="Epochs without sufficient improvement",
    )

    patience_ax.axhline(
        patience,
        color=orange,
        linestyle="--",
        label="Configured patience",
    )

    patience_ax.set_title("D. Early stopping progress")
    patience_ax.set_ylabel("Patience counter")

    for axis in axes.flat:
        axis.axvline(
            best_epoch,
            color=green,
            linestyle=":",
            linewidth=2,
            label=f"Restored epoch: {best_epoch}",
        )

        axis.set_xlabel("Epoch")
        axis.grid(True, alpha=0.18)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(loc="best", fontsize=8, frameon=False)

        if len(epochs) <= 15:
            axis.set_xticks(epochs)

    figure.suptitle(
        "LSTM Purchase Timing - Training Performance\n"
        f"Restored checkpoint: epoch {best_epoch} | "
        f"Completed epochs: {len(history)}",
        fontsize=17,
        fontweight="bold",
    )

    return figure
