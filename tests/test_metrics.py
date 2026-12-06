"""Tests for binary classification evaluation."""

import numpy as np
import pytest

from src.models.metrics import evaluate_classification


def test_perfect_predictions() -> None:
    result = evaluate_classification(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]:
        assert result[metric] == 1.0


def test_confusion_matrix() -> None:
    result = evaluate_classification(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.8, 0.2, 0.9]),
    )

    assert result["true_positives"] == 1
    assert result["true_negatives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1


def test_partial_accuracy() -> None:
    result = evaluate_classification(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.8, 0.2, 0.9]),
    )

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1_score"] == 0.5


def test_threshold_boundary() -> None:
    result = evaluate_classification(
        np.array([0, 1]),
        np.array([0.49, 0.5]),
    )

    assert result["accuracy"] == 1.0


def test_custom_threshold() -> None:
    result = evaluate_classification(
        np.array([0, 1]),
        np.array([0.3, 0.4]),
        threshold=0.35,
    )

    assert result["accuracy"] == 1.0


def test_no_positive_predictions() -> None:
    result = evaluate_classification(
        np.array([0, 1]),
        np.array([0.1, 0.2]),
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0


def test_auc_uses_probabilities() -> None:
    result = evaluate_classification(
        np.array([0, 1]),
        np.array([0.1, 0.2]),
    )

    assert result["roc_auc"] == 1.0


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 0.0, 1.0, 1.1],
)
def test_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="Threshold"):
        evaluate_classification(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            threshold=threshold,
        )


def test_invalid_labels() -> None:
    with pytest.raises(ValueError, match="binary"):
        evaluate_classification(
            np.array([0, 2]),
            np.array([0.2, 0.8]),
        )


def test_single_class() -> None:
    with pytest.raises(ValueError, match="Both classes"):
        evaluate_classification(
            np.array([1, 1]),
            np.array([0.2, 0.8]),
        )


def test_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="lengths"):
        evaluate_classification(
            np.array([0, 1]),
            np.array([0.8]),
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, np.nan, np.inf],
)
def test_invalid_probabilities(
    probability: float,
) -> None:
    with pytest.raises(ValueError):
        evaluate_classification(
            np.array([0, 1]),
            np.array([0.2, probability]),
        )


def test_empty_inputs() -> None:
    with pytest.raises(ValueError, match="lengths"):
        evaluate_classification(
            np.array([]),
            np.array([]),
        )


def test_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        evaluate_classification(
            np.array([[0], [1]]),
            np.array([0.2, 0.8]),
        )