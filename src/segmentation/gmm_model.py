"""Gaussian Mixture Model for customer segmentation."""

import json
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.segmentation.kmeans_model import (
    get_cluster_candidates,
)
from src.segmentation.metrics import evaluate_clustering
from src.segmentation.preprocessing import (
    build_segmentation_preprocessor,
)
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_gmm(
    n_components: int,
) -> GaussianMixture:
    """Build a configured Gaussian Mixture Model."""

    if type(n_components) is not int or n_components < 2:
        raise ValueError(
            "Component count must be an integer of at least two"
        )

    config = load_config()

    settings = config["segmentation"]["gmm"]

    return GaussianMixture(
        n_components=n_components,
        covariance_type=settings["covariance_type"],
        n_init=settings["n_init"],
        max_iter=settings["max_iter"],
        tol=settings["tol"],
        reg_covar=settings["reg_covar"],
        random_state=config["project"]["random_seed"],
    )


def build_gmm_pipeline(
    n_components: int,
) -> Pipeline:
    """Combine preprocessing and Gaussian mixture clustering."""

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_segmentation_preprocessor(),
            ),
            (
                "model",
                build_gmm(n_components),
            ),
        ]
    )


def evaluate_gmm_candidates(
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, Pipeline]:
    """Evaluate GMM candidates and select the lowest BIC."""

    candidates = get_cluster_candidates()

    if len(X) <= max(candidates):
        raise ValueError(
            "Customer count must exceed maximum component count"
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

    fitted_models: dict[int, GaussianMixture] = {}

    with threadpool_limits(limits=1):

        for n_components in candidates:

            logger.info(
                "Evaluating GMM with %d components",
                n_components,
            )

            model = build_gmm(n_components)

            start = perf_counter()

            model.fit(transformed)

            training_seconds = (
                perf_counter() - start
            )

            labels = model.predict(transformed)

            probabilities = model.predict_proba(
                transformed
            )

            if not np.isfinite(probabilities).all():
                raise ValueError(
                    "Non-finite membership probabilities"
                )

            if not np.allclose(
                probabilities.sum(axis=1),
                1.0,
            ):
                raise ValueError(
                    "Invalid membership probability sums"
                )

            observed_clusters = len(
                np.unique(labels)
            )

            if observed_clusters != n_components:

                logger.warning(
                    "Requested %d components but observed %d clusters",
                    n_components,
                    observed_clusters,
                )

                continue

            metrics = evaluate_clustering(
                transformed,
                labels,
            )

            aic = float(model.aic(transformed))

            bic = float(model.bic(transformed))

            log_likelihood = float(
                model.score(transformed)
            )

            if not np.isfinite(
                [aic, bic, log_likelihood]
            ).all():
                raise ValueError(
                    "Non-finite GMM evaluation metrics"
                )

            confidence = probabilities.max(axis=1)

            result = {
                "algorithm": "gmm",
                "n_clusters": n_components,
                "n_customers": metrics["n_customers"],
                "aic": aic,
                "bic": bic,
                "average_log_likelihood": log_likelihood,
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
                "mean_membership_probability": float(
                    confidence.mean()
                ),
                "min_membership_probability": float(
                    confidence.min()
                ),
                "iterations": int(model.n_iter_),
                "converged": bool(model.converged_),
                "training_seconds": float(
                    training_seconds
                ),
            }

            results.append(result)

            fitted_models[n_components] = model

            logger.info(
                "GMM k=%d | BIC=%.4f | silhouette=%.4f | DB=%.4f",
                n_components,
                bic,
                metrics["silhouette_score"],
                metrics["davies_bouldin_index"],
            )

    if not results:
        raise RuntimeError(
            "No valid GMM candidates were produced"
        )

    comparison = pd.DataFrame(results)

    eligible = comparison.loc[
        comparison["converged"]
    ]

    if eligible.empty:
        raise RuntimeError(
            "No GMM candidates converged"
        )

    ranked = eligible.sort_values(
        [
            "bic",
            "silhouette_score",
            "davies_bouldin_index",
            "n_clusters",
        ],
        ascending=[
            True,
            False,
            True,
            True,
        ],
    )

    best_components = int(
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
                fitted_models[best_components],
            ),
        ]
    )

    comparison = comparison.sort_values(
        "n_clusters"
    ).reset_index(drop=True)

    logger.info(
        "Provisional GMM selection: %d components",
        best_components,
    )

    return comparison, best_pipeline