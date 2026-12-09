
"""Generate classical machine learning evaluation figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from sklearn.metrics import auc, roc_curve

from src.utils.config import load_config


MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "knn": "KNN",
}


def validate_plot_records(
    records: pd.DataFrame,
    required_columns: list[str],
) -> None:
    """Validate the records required by a visualization."""

    if records.empty:
        raise ValueError("Plot records cannot be empty")

    if records.columns.duplicated().any():
        raise ValueError("Duplicate plot columns")

    missing = set(required_columns) - set(records.columns)

    if missing:
        raise ValueError(
            f"Missing plot columns: {sorted(missing)}"
        )

    if records[required_columns].isna().any().any():
        raise ValueError("Missing plot values")


def validate_prediction_arrays(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate paired numerical prediction arrays."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError(
            "Plot arrays must be one-dimensional"
        )

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError(
            "Invalid plot array lengths"
        )

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError(
            "Plot arrays contain non-finite values"
        )

    return actual, predicted


def plot_roc_comparison(
    actual: np.ndarray,
    probabilities: dict[str, np.ndarray],
) -> Figure:
    """Compare validation ROC curves for trained classifiers."""

    if not probabilities:
        raise ValueError("No classifier probabilities")

    curves = []

    for name, values in probabilities.items():

        y, scores = validate_prediction_arrays(
            actual,
            values,
        )

        if set(np.unique(y)) != {0.0, 1.0}:
            raise ValueError(
                "ROC analysis requires both binary classes"
            )

        if (scores < 0).any() or (scores > 1).any():
            raise ValueError(
                "Invalid ROC probabilities"
            )

        fpr, tpr, _ = roc_curve(y, scores)

        score = auc(fpr, tpr)

        curves.append((name, fpr, tpr, score))

    curves.sort(key=lambda item: (-item[3], item[0]))

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, fpr, tpr, score in curves:

        label = MODEL_LABELS.get(name, name)

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{label} (AUC = {score:.4f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier",
    )

    ax.set(
        title="Customer Churn — Validation ROC Comparison",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig


def plot_confusion_matrices(
    records: pd.DataFrame,
) -> Figure:
    """Generate confusion matrices for all classifiers."""

    columns = [
        "model_name",
        "roc_auc",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]

    validate_plot_records(records, columns)

    counts = records[columns[2:]].to_numpy(dtype=float)

    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError(
            "Invalid confusion matrix values"
        )

    if records["model_name"].duplicated().any():
        raise ValueError(
            "Duplicate confusion matrix models"
        )

    ranked = records.sort_values(
        "roc_auc",
        ascending=False,
    )

    n_models = len(ranked)

    n_columns = min(3, n_models)

    n_rows = (n_models + n_columns - 1) // n_columns

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4.5 * n_columns, 4 * n_rows),
        squeeze=False,
    )

    maximum = max(1, float(counts.max()))

    for ax, row in zip(
        axes.flat,
        ranked.itertuples(index=False),
    ):

        matrix = np.array([
            [row.true_negatives, row.false_positives],
            [row.false_negatives, row.true_positives],
        ])

        ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=maximum,
        )

        for i in range(2):
            for j in range(2):

                value = int(matrix[i, j])

                ax.text(
                    j,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color=(
                        "white"
                        if value > maximum / 2
                        else "black"
                    ),
                )

        ax.set_xticks([0, 1], ["Retained", "Churn"])
        ax.set_yticks([0, 1], ["Retained", "Churn"])

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")

        ax.set_title(
            MODEL_LABELS.get(
                row.model_name,
                row.model_name,
            )
        )

    for ax in list(axes.flat)[n_models:]:
        ax.set_visible(False)

    fig.suptitle(
        "Customer Churn — Validation Confusion Matrices",
        fontsize=16,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    return fig


def plot_classification_comparison(
    records: pd.DataFrame,
) -> Figure:
    """Compare classification metrics across trained models."""

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    validate_plot_records(
        records,
        ["model_name", *metrics],
    )

    values = records[metrics].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError(
            "Invalid classification plot metrics"
        )

    ranked = records.sort_values(
        "roc_auc",
        ascending=False,
    )

    positions = np.arange(len(ranked))

    width = 0.15

    fig, ax = plt.subplots(figsize=(13, 7))

    for index, metric in enumerate(metrics):

        ax.bar(
            positions + (index - 2) * width,
            ranked[metric],
            width=width,
            label=metric.replace("_", " ").title(),
        )

    labels = [
        MODEL_LABELS.get(name, name)
        for name in ranked["model_name"]
    ]

    ax.set_xticks(
        positions,
        labels,
        rotation=15,
        ha="right",
    )

    ax.set(
        title="Classical Classifier Performance Comparison",
        ylabel="Validation Score",
        ylim=(0, 1.08),
    )

    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    return fig


def plot_regression_comparison(
    records: pd.DataFrame,
) -> Figure:
    """Compare CLV regression error and R-squared metrics."""

    columns = [
        "experiment_id",
        "mae",
        "rmse",
        "r2",
    ]

    validate_plot_records(records, columns)

    values = records[["mae", "rmse", "r2"]].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite regression plot metrics"
        )

    if (
        (records[["mae", "rmse"]] < 0).any().any()
        or (records["r2"] > 1).any()
        or (records["rmse"] < records["mae"]).any()
    ):
        raise ValueError(
            "Invalid regression plot metrics"
        )

    ranked = records.sort_values(
        "r2",
        ascending=False,
    )

    labels = [
        str(value)[:8]
        for value in ranked["experiment_id"]
    ]

    if len(set(labels)) != len(labels):
        labels = ranked["experiment_id"].astype(str).tolist()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.5),
    )

    target = load_config()[
        "modeling"
    ]["performance_targets"]["clv_r2"]

    for ax, metric in zip(
        axes,
        ["mae", "rmse", "r2"],
    ):

        bars = ax.bar(labels, ranked[metric])

        ax.bar_label(
            bars,
            fmt="%.4f" if metric == "r2" else "%.2f",
            padding=3,
        )

        ax.set_title(metric.upper())
        ax.set_xlabel("Experiment ID")
        ax.tick_params(axis="x", rotation=15)
        ax.margins(y=0.18)
        ax.grid(axis="y", alpha=0.2)

        if metric == "r2":

            ax.axhline(
                target,
                color="gray",
                linestyle="--",
                label=f"PRD target: {target:.2f}",
            )

            ax.legend()

    fig.suptitle(
        "CLV Regression — Validation Performance",
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    return fig


def plot_actual_vs_predicted(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str,
) -> Figure:
    """Visualize observed and predicted future CLV."""

    actual, predicted = validate_prediction_arrays(
        actual,
        predicted,
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    if lower == upper:
        lower -= 1
        upper += 1

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        actual,
        predicted,
        alpha=0.45,
        s=22,
        edgecolors="none",
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="gray",
        label="Perfect prediction",
    )

    ax.set(
        title=f"Actual vs Predicted CLV — {model_name}",
        xlabel="Actual Future CLV",
        ylabel="Predicted Future CLV",
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig


def plot_regression_residuals(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str,
) -> Figure:
    """Visualize CLV residual patterns and distribution."""

    actual, predicted = validate_prediction_arrays(
        actual,
        predicted,
    )

    residuals = actual - predicted

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    axes[0].scatter(
        predicted,
        residuals,
        alpha=0.45,
        s=22,
        edgecolors="none",
    )

    axes[0].axhline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[0].set(
        title="Residuals vs Predicted CLV",
        xlabel="Predicted CLV",
        ylabel="Actual minus Predicted",
    )

    axes[1].hist(
        residuals,
        bins=30,
        edgecolor="white",
    )

    axes[1].axvline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[1].set(
        title="Residual Distribution",
        xlabel="Residual",
        ylabel="Customer Count",
    )

    for ax in axes:
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"CLV Residual Analysis — {model_name}",
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    return fig
