"""Evaluation metrics for customer lifetime value regression."""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def evaluate_regression(
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, RMSE and R-squared."""

    actual = np.asarray(y_true, dtype=float)

    predicted = np.asarray(
        predictions,
        dtype=float,
    )

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError(
            "Regression inputs must be one-dimensional"
        )

    if len(actual) < 2:
        raise ValueError(
            "At least two regression observations are required"
        )

    if len(actual) != len(predicted):
        raise ValueError(
            "Regression input lengths do not match"
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            "Actual values contain non-finite numbers"
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Predictions contain non-finite numbers"
        )

    if np.all(actual == actual[0]):
        raise ValueError(
            "R-squared requires non-constant actual values"
        )

    return {
        "mae": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),
        "rmse": float(
            root_mean_squared_error(
                actual,
                predicted,
            )
        ),
        "r2": float(
            r2_score(
                actual,
                predicted,
            )
        ),
    }