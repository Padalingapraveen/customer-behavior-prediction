
"""Generate ANN learning curve visualizations."""

import numpy as np
import pandas as pd

from matplotlib.figure import Figure

from src.utils.config import load_config


def resolve_metric_column(
    history: pd.DataFrame,
    metric: str,
) -> str:
    """Resolve the validation metric column in training history."""

    candidates = [
        f"validation_{metric}",
        metric,
    ]

    for name in candidates:
        if name in history.columns:
            return name

    raise ValueError(
        f"Missing training history metric: {metric}"
    )


def validate_training_history(
    history: pd.DataFrame,
    best_epoch: int,
) -> None:
    """Validate the epoch history used for visualization."""

    if not isinstance(history, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if history.empty:
        raise ValueError("Training history is empty")

    if history.columns.duplicated().any():
        raise ValueError("Duplicate history columns")

    required = {
        "epoch",
        "training_loss",
        "validation_loss",
        "patience_counter",
    }

    missing = required - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing history columns: {sorted(missing)}"
        )

    epochs = history["epoch"].to_numpy()

    if not np.array_equal(
        epochs,
        np.arange(1, len(history) + 1),
    ):
        raise ValueError(
            "Epochs must be consecutive and start at one"
        )

    if (
        isinstance(best_epoch, bool)
        or not isinstance(best_epoch, (int, np.integer))
        or not 1 <= best_epoch <= len(history)
    ):
        raise ValueError("Invalid best epoch")

    for name in [
        "training_loss",
        "validation_loss",
        "patience_counter",
    ]:

        values = history[name].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError(
                f"Invalid history values: {name}"
            )

    counters = history["patience_counter"].to_numpy(
        dtype=float
    )

    if not np.equal(counters, np.floor(counters)).all():
        raise ValueError("Invalid patience counter")

    for metric in ["roc_auc", "recall"]:

        column = resolve_metric_column(history, metric)

        values = history[column].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
        ):
            raise ValueError(
                f"Invalid validation metric: {metric}"
            )


def plot_ann_learning_curves(
    history: pd.DataFrame,
    best_epoch: int,
) -> Figure:
    """Create four report-ready ANN learning curve panels."""

    validate_training_history(
        history,
        best_epoch,
    )

    config = load_config()

    targets = config["modeling"]["performance_targets"]

    patience = config["modeling"]["ann"][
        "early_stopping"
    ]["patience"]

    auc_column = resolve_metric_column(
        history,
        "roc_auc",
    )

    recall_column = resolve_metric_column(
        history,
        "recall",
    )

    epochs = history["epoch"].to_numpy()

    figure = Figure(
        figsize=(13, 9),
        facecolor="white",
        layout="constrained",
    )

    axes = figure.subplots(2, 2)

    loss_ax = axes[0, 0]
    auc_ax = axes[0, 1]
    recall_ax = axes[1, 0]
    patience_ax = axes[1, 1]

    blue = "#2563EB"
    teal = "#0D9488"
    orange = "#D97706"
    green = "#15803D"

    loss_ax.plot(
        epochs,
        history["training_loss"],
        color=blue,
        marker="o",
        markersize=4,
        label="Training loss",
    )

    loss_ax.plot(
        epochs,
        history["validation_loss"],
        color=teal,
        marker="s",
        markersize=4,
        label="Validation loss",
    )

    loss_ax.set_title(
        "A. Training and validation loss",
        fontweight="bold",
    )

    loss_ax.set_ylabel("Binary cross-entropy")

    auc_ax.plot(
        epochs,
        history[auc_column],
        color=blue,
        marker="o",
        markersize=4,
        label="Validation ROC-AUC",
    )

    auc_ax.axhline(
        targets["churn_roc_auc"],
        color=orange,
        linestyle="--",
        label="PRD target",
    )

    auc_ax.set_title(
        "B. Validation ROC-AUC",
        fontweight="bold",
    )

    auc_ax.set_ylabel("ROC-AUC")

    recall_ax.plot(
        epochs,
        history[recall_column],
        color=teal,
        marker="o",
        markersize=4,
        label="Validation recall",
    )

    recall_ax.axhline(
        targets["churn_recall"],
        color=orange,
        linestyle="--",
        label="PRD target",
    )

    recall_ax.set_title(
        "C. Validation recall",
        fontweight="bold",
    )

    recall_ax.set_ylabel("Recall")
    recall_ax.set_ylim(0, 1.05)

    patience_ax.bar(
        epochs,
        history["patience_counter"],
        color=blue,
        alpha=0.75,
        label="Epochs without improvement",
    )

    patience_ax.axhline(
        patience,
        color=orange,
        linestyle="--",
        label="Configured patience",
    )

    patience_ax.set_title(
        "D. Early stopping progress",
        fontweight="bold",
    )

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

        axis.grid(
            True,
            alpha=0.18,
        )

        axis.set_axisbelow(True)

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        axis.legend(
            loc="best",
            fontsize=8,
            frameon=False,
        )

        if len(epochs) <= 15:
            axis.set_xticks(epochs)

    figure.suptitle(
        "ANN Churn Prediction — Training Performance\n"
        f"Restored checkpoint: epoch {best_epoch} | "
        f"Completed epochs: {len(history)}",
        fontsize=17,
        fontweight="bold",
    )

    return figure
