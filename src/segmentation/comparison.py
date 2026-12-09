"""Compare customer segmentation algorithms."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.segmentation.gmm_model import (
    build_gmm_pipeline,
    evaluate_gmm_candidates,
)
from src.segmentation.kmeans_model import (
    evaluate_kmeans_candidates,
)
from src.segmentation.metrics import evaluate_clustering
from src.utils.logger import get_logger

logger = get_logger(__name__)


def combine_comparisons(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> pd.DataFrame:
    """Combine algorithm results using common evaluation fields."""

    required = {
        "algorithm",
        "n_clusters",
        "n_customers",
        "silhouette_score",
        "davies_bouldin_index",
    }

    frames = []

    for algorithm, results in [
        ("kmeans", kmeans_results),
        ("gmm", gmm_results),
    ]:

        if results.empty:
            raise ValueError(
                f"Empty {algorithm} comparison"
            )

        missing = required.difference(
            results.columns
        )

        if missing:
            raise ValueError(
                f"Missing comparison columns: {sorted(missing)}"
            )

        frame = results.copy(deep=True)

        if not frame["algorithm"].eq(
            algorithm
        ).all():
            raise ValueError(
                f"Invalid algorithm identifier: {algorithm}"
            )

        if frame["n_clusters"].duplicated().any():
            raise ValueError(
                f"Duplicate {algorithm} candidates"
            )

        metrics = frame[
            [
                "silhouette_score",
                "davies_bouldin_index",
            ]
        ].to_numpy(dtype=float)

        if not np.isfinite(metrics).all():
            raise ValueError(
                "Non-finite comparison metrics"
            )

        if not frame["silhouette_score"].between(
            -1, 1
        ).all():
            raise ValueError(
                "Invalid silhouette score"
            )

        if (
            frame["davies_bouldin_index"] < 0
        ).any():
            raise ValueError(
                "Invalid Davies-Bouldin index"
            )

        status_column = (
            "iteration_limit_reached"
            if algorithm == "kmeans"
            else "converged"
        )

        if status_column not in frame.columns:
            raise ValueError(
                f"Missing convergence field: {status_column}"
            )

        status = frame[status_column]

        if not pd.api.types.is_bool_dtype(
            status
        ) or status.isna().any():
            raise ValueError(
                "Invalid convergence status"
            )

        frame["eligible"] = (
            ~status
            if algorithm == "kmeans"
            else status
        )

        frames.append(frame)

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    if combined["n_customers"].nunique() != 1:
        raise ValueError(
            "Algorithms evaluated different customer counts"
        )

    return combined


def rank_candidates(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """Rank eligible candidates using common clustering metrics."""

    eligible = comparison.loc[
        comparison["eligible"]
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No eligible segmentation candidates"
        )

    ranked = eligible.sort_values(
        [
            "silhouette_score",
            "davies_bouldin_index",
            "n_clusters",
            "algorithm",
        ],
        ascending=[
            False,
            True,
            True,
            True,
        ],
    ).reset_index(drop=True)

    ranked["rank"] = np.arange(
        1,
        len(ranked) + 1,
    )

    return ranked


def select_best_candidate(
    comparison: pd.DataFrame,
) -> dict[str, Any]:
    """Return the highest-ranked eligible candidate."""

    ranked = rank_candidates(comparison)

    return ranked.iloc[0].to_dict()


def compare_segmentation_models(
    X: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    Pipeline,
    dict[str, Pipeline],
]:
    """Evaluate both algorithms and return the selected model."""

    kmeans_results, kmeans_pipeline = (
        evaluate_kmeans_candidates(X)
    )

    gmm_results, gmm_pipeline = (
        evaluate_gmm_candidates(X)
    )

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    best = select_best_candidate(
        comparison
    )

    algorithm = str(best["algorithm"])

    n_clusters = int(best["n_clusters"])

    models = {
        "kmeans": kmeans_pipeline,
        "gmm": gmm_pipeline,
    }

    selected_pipeline = models[algorithm]

    estimator = selected_pipeline.named_steps[
        "model"
    ]

    if algorithm == "gmm":

        if estimator.n_components != n_clusters:

            selected_pipeline = build_gmm_pipeline(
                n_clusters
            )

            with threadpool_limits(limits=1):
                selected_pipeline.fit(X)

            if not selected_pipeline.named_steps[
                "model"
            ].converged_:
                raise RuntimeError(
                    "Selected GMM failed to converge"
                )

    elif estimator.n_clusters != n_clusters:

        raise RuntimeError(
            "Selected K-Means cluster count mismatch"
        )

    with threadpool_limits(limits=1):

        transformed = selected_pipeline.named_steps[
            "preprocessing"
        ].transform(X)

        labels = selected_pipeline.predict(X)

        metrics = evaluate_clustering(
            transformed,
            labels,
        )

    if metrics["n_clusters"] != n_clusters:
        raise RuntimeError(
            "Selected model cluster count mismatch"
        )

    for metric in [
        "silhouette_score",
        "davies_bouldin_index",
    ]:

        if not np.isclose(
            metrics[metric],
            best[metric],
            rtol=1e-7,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Selected model metric mismatch: {metric}"
            )

    comparison["selected"] = (
        comparison["algorithm"].eq(algorithm)
        & comparison["n_clusters"].eq(n_clusters)
    )

    logger.info(
        "Selected segmentation model: %s with %d clusters",
        algorithm,
        n_clusters,
    )

    return comparison, selected_pipeline, models