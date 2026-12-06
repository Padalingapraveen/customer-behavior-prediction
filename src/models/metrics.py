"""Evaluation metrics for customer churn classification."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Evaluate binary churn predictions."""

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)

    if y_true.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Expected one-dimensional inputs")

    if len(y_true) == 0 or len(y_true) != len(probabilities):
        raise ValueError("Invalid prediction lengths")

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between zero and one")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Invalid binary labels")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Both classes are required")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Invalid probability range")

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "threshold": float(threshold),
    }