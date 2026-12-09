"""Execute the complete customer segmentation workflow."""

from typing import Any

import numpy as np
import pandas as pd

from src.segmentation.comparison import (
    compare_segmentation_models,
    rank_candidates,
)
from src.segmentation.dataset import (
    get_segmentation_inputs,
    load_segmentation_dataset,
)
from src.segmentation.persistence import (
    save_dataframe,
    save_model,
    save_selected_model,
)
from src.segmentation.profiling import (
    generate_customer_segmentation,
)
from src.utils.config import (
    get_project_path,
    load_config,
)
from src.utils.logger import (
    configure_logging,
    get_logger,
)

logger = get_logger(__name__)


def run_segmentation() -> dict[str, Any]:
    """Train, compare, profile and persist customer segments."""

    config = load_config()

    output = config["segmentation"]["output"]

    model_directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    processed_directory = get_project_path(
        config["paths"]["processed_data"]
    )

    logger.info(
        "Starting customer segmentation pipeline"
    )

    dataset = load_segmentation_dataset()

    X = get_segmentation_inputs(dataset)

    comparison, pipeline, models = (
        compare_segmentation_models(X)
    )

    selected_rows = comparison.loc[
        comparison["selected"]
    ]

    if len(selected_rows) != 1:
        raise RuntimeError(
            "Exactly one segmentation model must be selected"
        )

    best = selected_rows.iloc[0]

    labels = pipeline.predict(X)

    assignments, profiles, names = (
        generate_customer_segmentation(
            dataset,
            labels,
        )
    )

    if len(assignments) != len(dataset):
        raise RuntimeError(
            "Customer assignment count mismatch"
        )

    if not np.isclose(
        profiles["historical_revenue"].sum(),
        dataset["monetary_total"].sum(),
    ):
        raise RuntimeError(
            "Historical revenue mismatch"
        )

    metadata = {
        "algorithm": str(best["algorithm"]),
        "n_clusters": int(best["n_clusters"]),
        "n_customers": int(len(dataset)),
        "n_features": int(X.shape[1]),
        "silhouette_score": float(
            best["silhouette_score"]
        ),
        "davies_bouldin_index": float(
            best["davies_bouldin_index"]
        ),
        "random_seed": int(
            config["project"]["random_seed"]
        ),
        "prediction_date": pd.Timestamp(
            dataset["prediction_date"].iloc[0]
        ).isoformat(),
    }

    ranked = rank_candidates(comparison)

    comparison = comparison.merge(
        ranked[
            [
                "algorithm",
                "n_clusters",
                "rank",
            ]
        ],
        on=[
            "algorithm",
            "n_clusters",
        ],
        how="left",
        validate="one_to_one",
    )

    comparison = comparison.sort_values(
        [
            "rank",
            "algorithm",
            "n_clusters",
        ],
        na_position="last",
    ).reset_index(drop=True)

    paths = {
        "kmeans_model": (
            model_directory
            / output["kmeans_model"]
        ),
        "gmm_model": (
            model_directory
            / output["gmm_model"]
        ),
        "selected_model": (
            model_directory
            / output["selected_model"]
        ),
        "comparison": (
            model_directory
            / output["comparison"]
        ),
        "assignments": (
            processed_directory
            / output["assignments"]
        ),
        "profiles": (
            processed_directory
            / output["profiles"]
        ),
    }

    save_model(
        models["kmeans"],
        paths["kmeans_model"],
        X,
    )

    save_model(
        models["gmm"],
        paths["gmm_model"],
        X,
    )

    save_selected_model(
        pipeline,
        names,
        metadata,
        paths["selected_model"],
        X,
    )

    save_dataframe(
        comparison,
        paths["comparison"],
    )

    save_dataframe(
        assignments,
        paths["assignments"],
    )

    save_dataframe(
        profiles,
        paths["profiles"],
    )

    logger.info(
        "Customer segmentation pipeline completed"
    )

    return {
        "metadata": metadata,
        "comparison": comparison,
        "assignments": assignments,
        "profiles": profiles,
        "segment_names": names,
        "paths": paths,
    }


def main() -> None:
    """Run segmentation and display the final summary."""

    configure_logging()

    result = run_segmentation()

    print("\nCUSTOMER SEGMENTATION SUMMARY")

    for key, value in result["metadata"].items():
        print(f"{key}: {value}")

    columns = [
        "cluster_id",
        "segment_name",
        "customer_count",
        "customer_share_pct",
        "historical_revenue",
        "revenue_share_pct",
    ]

    print("\nCUSTOMER SEGMENT PROFILES")

    print(
        result["profiles"][columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSAVED ARTIFACTS")

    for name, path in result["paths"].items():
        print(
            f"{name}: {path} "
            f"({path.stat().st_size:,} bytes)"
        )

    print("\nSEGMENTATION PIPELINE COMPLETED")


if __name__ == "__main__":
    main()