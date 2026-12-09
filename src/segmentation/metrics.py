"""Evaluation metrics for customer segmentation models."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Evaluate cluster quality and customer distribution."""

    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)

    if X.ndim != 2:
        raise ValueError(
            "Clustering inputs must be two-dimensional"
        )

    if labels.ndim != 1:
        raise ValueError(
            "Cluster labels must be one-dimensional"
        )

    if len(X) != len(labels):
        raise ValueError(
            "Input and label lengths do not match"
        )

    if len(X) < 3 or X.shape[1] == 0:
        raise ValueError(
            "Insufficient clustering inputs"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Clustering inputs contain non-finite values"
        )

    if not np.issubdtype(
        labels.dtype,
        np.integer,
    ):
        raise ValueError(
            "Cluster labels must be integers"
        )

    if (labels < 0).any():
        raise ValueError(
            "Cluster labels cannot be negative"
        )

    unique_labels, counts = np.unique(
        labels,
        return_counts=True,
    )

    n_clusters = len(unique_labels)

    if not 2 <= n_clusters < len(X):
        raise ValueError(
            "Invalid number of observed clusters"
        )

    silhouette = float(
        silhouette_score(X, labels)
    )

    davies_bouldin = float(
        davies_bouldin_score(X, labels)
    )

    if not np.isfinite(
        [silhouette, davies_bouldin]
    ).all():
        raise ValueError(
            "Clustering metrics are non-finite"
        )

    cluster_sizes = {
        int(label): int(count)
        for label, count in zip(
            unique_labels,
            counts,
        )
    }

    return {
        "n_clusters": int(n_clusters),
        "n_customers": int(len(X)),
        "silhouette_score": silhouette,
        "davies_bouldin_index": davies_bouldin,
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "min_cluster_share": float(
            counts.min() / len(X)
        ),
        "max_cluster_share": float(
            counts.max() / len(X)
        ),
        "cluster_sizes": cluster_sizes,
    }