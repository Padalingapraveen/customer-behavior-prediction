
"""Reproduce validation predictions from saved classical models."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.models.metrics import evaluate_classification
from src.models.regression_metrics import evaluate_regression
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLASSIFICATION_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
)

REGRESSION_METRICS = (
    "mae",
    "rmse",
    "r2",
)


def load_saved_model(
    artifact_directory: Path,
    filename: str,
) -> Any:
    """Load a trusted local versioned model artifact."""

    root = artifact_directory.resolve()

    path = (root / filename).resolve()

    if (
        Path(filename).name != filename
        or path.parent != root
        or path.suffix != ".joblib"
    ):
        raise ValueError(
            f"Invalid model artifact path: {filename}"
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {path}"
        )

    model = joblib.load(path)

    if not callable(getattr(model, "predict", None)):
        raise TypeError(
            "Saved artifact does not support prediction"
        )

    return model


def verify_metric_consistency(
    recorded: pd.Series,
    reproduced: dict[str, Any],
    metric_names: tuple[str, ...],
) -> None:
    """Require reproduced metrics to match experiment records."""

    for metric in metric_names:

        if metric not in recorded or metric not in reproduced:
            raise ValueError(
                f"Missing verification metric: {metric}"
            )

        expected = float(recorded[metric])

        actual = float(reproduced[metric])

        if not np.isfinite([expected, actual]).all():
            raise ValueError(
                f"Non-finite verification metric: {metric}"
            )

        if not np.isclose(
            expected,
            actual,
            rtol=1e-7,
            atol=1e-8,
        ):
            raise ValueError(
                f"Metric reproduction mismatch for {metric}: "
                f"recorded={expected}, reproduced={actual}"
            )


def validate_prediction_inputs(
    X: pd.DataFrame,
    y: pd.Series,
    expected_customers: int,
) -> None:
    """Validate customer alignment before prediction."""

    if X.empty or y.empty:
        raise ValueError(
            "Prediction inputs cannot be empty"
        )

    if len(X) != len(y):
        raise ValueError(
            "Prediction input and target lengths differ"
        )

    if len(X) != expected_customers:
        raise ValueError(
            "Unexpected validation customer count"
        )

    if not X.index.equals(y.index):
        raise ValueError(
            "Prediction inputs and targets are misaligned"
        )

    if X.columns.duplicated().any():
        raise ValueError(
            "Duplicate prediction feature columns"
        )

    if X.isna().any().any() or y.isna().any():
        raise ValueError(
            "Prediction inputs contain missing values"
        )


def reproduce_classification(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    record: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Reproduce classification probabilities and metrics."""

    validate_prediction_inputs(
        X,
        y,
        int(record["validation_customers"]),
    )

    if not callable(
        getattr(model, "predict_proba", None)
    ):
        raise TypeError(
            "Classifier does not support probabilities"
        )

    classes = np.asarray(model.classes_)

    if (
        classes.ndim != 1
        or len(classes) != 2
        or set(classes.tolist()) != {0, 1}
    ):
        raise ValueError(
            "Unexpected classifier classes"
        )

    positive_index = int(
        np.flatnonzero(classes == 1)[0]
    )

    probabilities = np.asarray(
        model.predict_proba(X),
        dtype=float,
    )

    if probabilities.shape != (len(X), 2):
        raise ValueError(
            "Invalid classification probability shape"
        )

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Invalid classification probabilities"
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
    ):
        raise ValueError(
            "Invalid classification probability sums"
        )

    churn_probabilities = probabilities[
        :, positive_index
    ]

    threshold = float(record["threshold"])

    metrics = evaluate_classification(
        y.to_numpy(),
        churn_probabilities,
        threshold,
    )

    verify_metric_consistency(
        record,
        metrics,
        CLASSIFICATION_METRICS,
    )

    logger.info(
        "Classification predictions reproduced: %s",
        record["model_name"],
    )

    return metrics, churn_probabilities


def reproduce_regression(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    record: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Reproduce CLV predictions and regression metrics."""

    validate_prediction_inputs(
        X,
        y,
        int(record["validation_customers"]),
    )

    predictions = np.asarray(
        model.predict(X),
        dtype=float,
    )

    if predictions.shape != (len(X),):
        raise ValueError(
            "Invalid regression prediction shape"
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Non-finite regression predictions"
        )

    metrics = evaluate_regression(
        y.to_numpy(),
        predictions,
    )

    verify_metric_consistency(
        record,
        metrics,
        REGRESSION_METRICS,
    )

    logger.info(
        "Regression predictions reproduced: %s",
        record["experiment_id"],
    )

    return metrics, predictions


def verify_saved_classifiers(
    records: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    artifact_directory: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Verify all validated classification experiments."""

    results = []

    probabilities = {}

    for _, record in records.iterrows():

        model = load_saved_model(
            artifact_directory,
            record["artifact_path"],
        )

        metrics, predictions = reproduce_classification(
            model,
            X,
            y,
            record,
        )

        model_name = record["model_name"]

        if model_name in probabilities:
            raise ValueError(
                f"Duplicate classifier: {model_name}"
            )

        probabilities[model_name] = predictions

        results.append({
            "experiment_id": record["experiment_id"],
            "model_name": model_name,
            "artifact_path": record["artifact_path"],
            "validation_customers": len(X),
            **metrics,
            "verified": True,
        })

    if not results:
        raise ValueError(
            "No classification experiments to verify"
        )

    return pd.DataFrame(results), probabilities


def verify_saved_regressors(
    records: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    artifact_directory: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Verify all validated CLV regression experiments."""

    results = []

    predictions = {}

    for _, record in records.iterrows():

        model = load_saved_model(
            artifact_directory,
            record["artifact_path"],
        )

        metrics, values = reproduce_regression(
            model,
            X,
            y,
            record,
        )

        experiment_id = record["experiment_id"]

        if experiment_id in predictions:
            raise ValueError(
                f"Duplicate regression experiment: {experiment_id}"
            )

        predictions[experiment_id] = values

        results.append({
            "experiment_id": experiment_id,
            "model_name": record["model_name"],
            "artifact_path": record["artifact_path"],
            "validation_customers": len(X),
            **metrics,
            "verified": True,
        })

    if not results:
        raise ValueError(
            "No regression experiments to verify"
        )

    return pd.DataFrame(results), predictions
