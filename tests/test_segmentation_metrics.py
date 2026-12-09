"""Unit tests for customer clustering evaluation."""

import numpy as np
import pytest

from src.segmentation.metrics import (
    evaluate_clustering,
)


@pytest.fixture
def clustered_data() -> tuple[np.ndarray, np.ndarray]:
    """Create two clearly separated customer groups."""

    X = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [0.2, 0.1],
            [10.0, 10.0],
            [10.1, 10.2],
            [10.2, 10.1],
        ]
    )

    labels = np.array(
        [0, 0, 0, 1, 1, 1]
    )

    return X, labels


def test_clustering_metrics(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Evaluate well-separated customer groups."""

    X, labels = clustered_data

    result = evaluate_clustering(X, labels)

    assert result["n_clusters"] == 2

    assert result["n_customers"] == 6

    assert result["silhouette_score"] > 0.9

    assert result["davies_bouldin_index"] < 0.1


def test_cluster_distribution(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Verify customer counts and proportions."""

    X, labels = clustered_data

    result = evaluate_clustering(X, labels)

    assert result["cluster_sizes"] == {
        0: 3,
        1: 3,
    }

    assert result["min_cluster_size"] == 3

    assert result["max_cluster_size"] == 3

    assert result["min_cluster_share"] == 0.5

    assert result["max_cluster_share"] == 0.5


def test_invalid_input_dimensions() -> None:
    """Reject one-dimensional feature inputs."""

    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        evaluate_clustering(
            np.array([1, 2, 3]),
            np.array([0, 0, 1]),
        )


def test_invalid_label_dimensions(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject multidimensional labels."""

    X, labels = clustered_data

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        evaluate_clustering(
            X,
            labels.reshape(-1, 1),
        )


def test_mismatched_lengths(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject inconsistent input and label lengths."""

    X, labels = clustered_data

    with pytest.raises(
        ValueError,
        match="lengths do not match",
    ):
        evaluate_clustering(
            X,
            labels[:-1],
        )


def test_insufficient_customers() -> None:
    """Reject datasets too small for evaluation."""

    with pytest.raises(
        ValueError,
        match="Insufficient",
    ):
        evaluate_clustering(
            np.array([[1, 2], [3, 4]]),
            np.array([0, 1]),
        )


def test_empty_features() -> None:
    """Reject inputs without numerical features."""

    with pytest.raises(
        ValueError,
        match="Insufficient",
    ):
        evaluate_clustering(
            np.empty((4, 0)),
            np.array([0, 0, 1, 1]),
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_inputs(
    clustered_data: tuple[np.ndarray, np.ndarray],
    value: float,
) -> None:
    """Reject invalid numerical observations."""

    X, labels = clustered_data

    X[0, 0] = value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluate_clustering(X, labels)


def test_non_integer_labels(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject floating-point cluster identifiers."""

    X, labels = clustered_data

    with pytest.raises(
        ValueError,
        match="must be integers",
    ):
        evaluate_clustering(
            X,
            labels.astype(float),
        )


def test_negative_labels(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject negative cluster identifiers."""

    X, labels = clustered_data

    labels[0] = -1

    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        evaluate_clustering(X, labels)


def test_single_cluster(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject a single observed cluster."""

    X, _ = clustered_data

    with pytest.raises(
        ValueError,
        match="Invalid number",
    ):
        evaluate_clustering(
            X,
            np.zeros(len(X), dtype=int),
        )


def test_one_cluster_per_customer(
    clustered_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject a unique cluster for every observation."""

    X, _ = clustered_data

    with pytest.raises(
        ValueError,
        match="Invalid number",
    ):
        evaluate_clustering(
            X,
            np.arange(len(X)),
        )