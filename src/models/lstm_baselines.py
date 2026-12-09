"""Training-only baselines for purchase timing regression."""

from dataclasses import dataclass

import numpy as np

from src.models.regression_metrics import evaluate_regression
from src.utils.config import load_config


@dataclass(frozen=True)
class TimingBaselines:
    """Store constant predictions fitted on training targets."""

    mean_days: float
    median_days: float
    training_customers: int


def validate_timing_targets(
    targets: np.ndarray,
) -> np.ndarray:
    """Validate observed purchase timing values."""

    values = np.asarray(
        targets,
        dtype=np.float64,
    )

    horizon = load_config()["features"][
        "churn_window_days"
    ]

    if values.ndim != 1:
        raise ValueError(
            "Timing targets must be one-dimensional."
        )

    if len(values) == 0:
        raise ValueError(
            "Timing targets cannot be empty."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Timing targets contain nonfinite values."
        )

    if (
        np.any(values < 0)
        or np.any(values >= horizon)
    ):
        raise ValueError(
            "Timing targets outside observation horizon."
        )

    return values


def fit_timing_baselines(
    training_targets: np.ndarray,
) -> TimingBaselines:
    """Fit mean and median using training targets only."""

    values = validate_timing_targets(
        training_targets
    )

    return TimingBaselines(
        mean_days=float(np.mean(values)),
        median_days=float(np.median(values)),
        training_customers=len(values),
    )


def predict_timing_baseline(
    baselines: TimingBaselines,
    sample_count: int,
    strategy: str,
) -> np.ndarray:
    """Generate constant purchase timing predictions."""

    if not isinstance(baselines, TimingBaselines):
        raise TypeError("Expected TimingBaselines.")

    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count <= 0
    ):
        raise ValueError(
            "Sample count must be a positive integer."
        )

    if (
        isinstance(baselines.training_customers, bool)
        or not isinstance(
            baselines.training_customers,
            int,
        )
        or baselines.training_customers <= 0
    ):
        raise ValueError(
            "Invalid baseline training customer count."
        )

    validate_timing_targets(
        np.array(
            [
                baselines.mean_days,
                baselines.median_days,
            ]
        )
    )

    if strategy == "mean":
        constant = baselines.mean_days

    elif strategy == "median":
        constant = baselines.median_days

    else:
        raise ValueError(
            f"Unsupported baseline strategy: {strategy}"
        )

    return np.full(
        sample_count,
        constant,
        dtype=np.float64,
    )


def evaluate_timing_baselines(
    baselines: TimingBaselines,
    evaluation_targets: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate fitted baselines without refitting."""

    actual = validate_timing_targets(
        evaluation_targets
    )

    results = {}

    for strategy in ("mean", "median"):

        predictions = predict_timing_baseline(
            baselines,
            len(actual),
            strategy,
        )

        results[strategy] = evaluate_regression(
            actual,
            predictions,
        )

    return results


def compare_timing_models(
    baselines: TimingBaselines,
    evaluation_targets: np.ndarray,
    lstm_predictions: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compare baseline and LSTM regression performance."""

    actual = validate_timing_targets(
        evaluation_targets
    )

    predictions = np.asarray(
        lstm_predictions,
        dtype=np.float64,
    )

    horizon = load_config()["features"][
        "churn_window_days"
    ]

    if predictions.ndim != 1:
        raise ValueError(
            "Predictions must be one-dimensional."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Predictions contain nonfinite values."
        )

    if (
        np.any(predictions < 0)
        or np.any(predictions > horizon)
    ):
        raise ValueError(
            "Predictions outside observation horizon."
        )

    results = evaluate_timing_baselines(
        baselines,
        actual,
    )

    results["lstm"] = evaluate_regression(
        actual,
        predictions,
    )

    return results