"""Prepare leakage-safe customer lifetime value inputs."""

import numpy as np
import pandas as pd

from src.models.dataset import get_predictor_columns


def get_regression_inputs(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract historical predictors and continuous CLV targets."""

    if dataset.empty:
        raise ValueError("Regression dataset is empty")

    numeric_columns = get_predictor_columns()

    predictor_columns = numeric_columns + ["country"]

    required_columns = predictor_columns + ["future_clv"]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing regression columns: {missing_columns}"
        )

    X = dataset[predictor_columns].copy()

    y = pd.to_numeric(
        dataset["future_clv"],
        errors="raise",
    ).astype(float)

    if X.isna().any().any():
        raise ValueError(
            "Regression predictors contain missing values"
        )

    if not np.isfinite(
        X[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Regression predictors contain non-finite values"
        )

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError(
            "Regression targets contain non-finite values"
        )

    return X, y.copy()