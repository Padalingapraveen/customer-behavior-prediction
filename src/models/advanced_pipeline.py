"""Train, tune and evaluate LightGBM and KNN churn models."""

import pandas as pd

from src.data.interim_loader import load_interim_dataset
from src.models.dataset import load_model_dataset
from src.models.ensemble_pipeline import (
    tune_and_evaluate,
    verify_split_manifest,
)
from src.models.knn_model import build_knn
from src.models.lightgbm_model import build_lightgbm
from src.models.preprocessing import (
    attach_customer_country,
    get_model_inputs,
)
from src.models.splitter import split_dataset
from src.utils.config import load_config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def run_advanced_training() -> pd.DataFrame:
    """Execute the Day 8 advanced classification workflow."""

    configure_logging()

    logger.info("Starting advanced classification training")

    dataset = load_model_dataset()

    transactions = load_interim_dataset(
        "customer_transactions"
    )

    dataset = attach_customer_country(
        dataset,
        transactions,
    )

    splits = split_dataset(dataset)

    # Preserve the original customer partitions.
    verify_split_manifest(splits)

    X_train, y_train = get_model_inputs(
        splits["train"]
    )

    X_val, y_val = get_model_inputs(
        splits["validation"]
    )

    models = {
        "lightgbm": build_lightgbm(),
        "knn": build_knn(),
    }

    results = []

    for name, pipeline in models.items():

        result = tune_and_evaluate(
            name,
            pipeline,
            X_train,
            y_train,
            X_val,
            y_val,
        )

        results.append(result)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        ["roc_auc", "recall"],
        ascending=False,
    ).reset_index(drop=True)

    columns = [
        "model_name",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "cv_seconds",
        "training_seconds",
    ]

    print("\nADVANCED CLASSIFICATION COMPARISON\n")

    print(
        comparison[columns].round(4).to_string(
            index=False
        )
    )

    targets = load_config()["modeling"][
        "performance_targets"
    ]

    print("\nVALIDATION PERFORMANCE TARGETS\n")

    for _, row in comparison.iterrows():

        auc_pass = (
            row["roc_auc"] >= targets["churn_roc_auc"]
        )

        recall_pass = (
            row["recall"] >= targets["churn_recall"]
        )

        print(
            f"{row['model_name']}: "
            f"ROC-AUC={'PASS' if auc_pass else 'BELOW TARGET'}, "
            f"Recall={'PASS' if recall_pass else 'BELOW TARGET'}"
        )

    logger.info(
        "Advanced classification training completed"
    )

    return comparison


if __name__ == "__main__":
    try:
        run_advanced_training()
    except Exception:
        logger.exception(
            "Advanced classification training failed"
        )
        raise