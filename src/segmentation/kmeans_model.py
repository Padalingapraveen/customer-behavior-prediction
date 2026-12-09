"""Configurable K-Means customer segmentation."""

import json
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.segmentation.metrics import evaluate_clustering
from src.segmentation.preprocessing import (
    build_segmentation_preprocessor,
)
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_cluster_candidates() -> list[int]:
    """Return the configured candidate cluster counts."""

    config = load_config()

    settings = config["segmentation"][
        "cluster_search"
    ]

    minimum = settings["min_clusters"]
    maximum = settings["max_clusters"]

    if (
        type(minimum) is not int
        or type(maximum) is not int
    ):
        raise ValueError(
            "Cluster limits must be integers"
        )

    if minimum < 2:
        raise ValueError(
            "Minimum clusters must be at least two"
        )

    if maximum < minimum:
        raise ValueError(
            "Maximum clusters cannot be below minimum"
        )

    return list(
        range(minimum, maximum + 1)
    )


def build_kmeans(
    n_clusters: int,
) -> KMeans:
    """Build a configured K-Means estimator."""

    if type(n_clusters) is not int or n_clusters < 2:
        raise ValueError(
            "Cluster count must be an integer of at least two"
        )

    config = load_config()

    settings = config["segmentation"]["kmeans"]

    return KMeans(
        n_clusters=n_clusters,
        init=settings["init"],
        n_init=settings["n_init"],
        max_iter=settings["max_iter"],
        tol=settings["tol"],
        algorithm=settings["algorithm"],
        random_state=config["project"]["random_seed"],
    )


def build_kmeans_pipeline(
    n_clusters: int,
) -> Pipeline:
    """Combine preprocessing and K-Means clustering."""

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_segmentation_preprocessor(),
            ),
            (
                "model",
                build_kmeans(n_clusters),
            ),
        ]
    )


def evaluate_kmeans_candidates(
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, Pipeline]:
    """Evaluate candidate models and return a provisional winner."""

    candidates = get_cluster_candidates()

    if len(X) <= max(candidates):
        raise ValueError(
            "Customer count must exceed maximum cluster count"
        )

    preprocessor = build_segmentation_preprocessor()

    transformed = preprocessor.fit_transform(X)

    distinct_rows = len(
        np.unique(
            transformed,
            axis=0,
        )
    )

    if distinct_rows < max(candidates):
        raise ValueError(
            "Insufficient distinct customer observations"
        )

    results: list[dict[str, Any]] = []

    fitted_models: dict[int, KMeans] = {}

    with threadpool_limits(limits=1):

        for n_clusters in candidates:

            logger.info(
                "Evaluating K-Means with %d clusters",
                n_clusters,
            )

            model = build_kmeans(n_clusters)

            start = perf_counter()

            labels = model.fit_predict(
                transformed
            )

            training_seconds = (
                perf_counter() - start
            )

            observed_clusters = len(
                np.unique(labels)
            )

            if observed_clusters != n_clusters:

                logger.warning(
                    "Requested %d clusters but observed %d",
                    n_clusters,
                    observed_clusters,
                )

                continue

            metrics = evaluate_clustering(
                transformed,
                labels,
            )

            result = {
                "algorithm": "kmeans",
                "n_clusters": n_clusters,
                "n_customers": metrics["n_customers"],
                "inertia": float(model.inertia_),
                "silhouette_score": metrics[
                    "silhouette_score"
                ],
                "davies_bouldin_index": metrics[
                    "davies_bouldin_index"
                ],
                "min_cluster_size": metrics[
                    "min_cluster_size"
                ],
                "max_cluster_size": metrics[
                    "max_cluster_size"
                ],
                "min_cluster_share": metrics[
                    "min_cluster_share"
                ],
                "max_cluster_share": metrics[
                    "max_cluster_share"
                ],
                "cluster_sizes": json.dumps(
                    metrics["cluster_sizes"],
                    sort_keys=True,
                ),
                "iterations": int(model.n_iter_),
                "iteration_limit_reached": bool(
                    model.n_iter_ >= model.max_iter
                ),
                "training_seconds": float(
                    training_seconds
                ),
            }

            results.append(result)

            fitted_models[n_clusters] = model

            logger.info(
                "K-Means k=%d | silhouette=%.4f | DB=%.4f",
                n_clusters,
                metrics["silhouette_score"],
                metrics["davies_bouldin_index"],
            )

    if not results:
        raise RuntimeError(
            "No valid K-Means candidates were produced"
        )

    comparison = pd.DataFrame(results)

    eligible = comparison.loc[
        ~comparison["iteration_limit_reached"]
    ]

    if eligible.empty:
        raise RuntimeError(
            "All K-Means candidates reached the iteration limit"
        )

    ranked = eligible.sort_values(
        [
            "silhouette_score",
            "davies_bouldin_index",
            "n_clusters",
        ],
        ascending=[
            False,
            True,
            True,
        ],
    )

    best_clusters = int(
        ranked.iloc[0]["n_clusters"]
    )

    best_pipeline = Pipeline(
        steps=[
            (
                "preprocessing",
                preprocessor,
            ),
            (
                "model",
                fitted_models[best_clusters],
            ),
        ]
    )

    comparison = comparison.sort_values(
        "n_clusters"
    ).reset_index(drop=True)

    logger.info(
        "Provisional K-Means selection: %d clusters",
        best_clusters,
    )

    return comparison, best_pipeline