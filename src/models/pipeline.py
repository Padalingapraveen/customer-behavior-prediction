"""Train, evaluate and persist baseline churn models."""

import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from src.data.interim_loader import load_interim_dataset
from src.models.dataset import load_model_dataset
from src.models.decision_tree import build_decision_tree
from src.models.experiment_logger import log_experiment
from src.models.logistic_regression import (
    build_logistic_regression,
)
from src.models.metrics import evaluate_classification
from src.models.preprocessing import (
    attach_customer_country,
    get_model_inputs,
)
from src.models.splitter import (
    save_split_manifest,
    split_dataset,
)
from src.utils.config import get_project_path, load_config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def train_and_evaluate(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Cross-validate, fit and evaluate a baseline pipeline."""

    config = load_config()

    settings = config["modeling"]

    seed = config["project"]["random_seed"]

    cv_settings = settings["cross_validation"]

    cv = StratifiedKFold(
        n_splits=cv_settings["n_splits"],
        shuffle=cv_settings["shuffle"],
        random_state=(
            seed if cv_settings["shuffle"] else None
        ),
    )

    logger.info("Starting cross-validation: %s", name)

    start = perf_counter()

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=cv_settings["scoring"],
        n_jobs=1,
        error_score="raise",
    )

    cv_seconds = perf_counter() - start

    logger.info(
        "%s CV ROC-AUC: %.4f +/- %.4f",
        name,
        scores.mean(),
        scores.std(),
    )

    start = perf_counter()

    pipeline.fit(X_train, y_train)

    training_seconds = perf_counter() - start

    positive_index = list(pipeline.classes_).index(1)

    probabilities = pipeline.predict_proba(
        X_val
    )[:, positive_index]

    metrics = evaluate_classification(
        y_val.to_numpy(),
        probabilities,
        threshold=settings["classification"][
            "probability_threshold"
        ],
    )

    directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    directory.mkdir(parents=True, exist_ok=True)

    experiment_id = uuid4().hex

    filename = settings["output"][name]

    artifact_path = directory / filename

    # Preserve a separate artifact for each logged experiment.
    versioned_path = directory / (
        f"{artifact_path.stem}_{experiment_id}"
        f"{artifact_path.suffix}"
    )

    joblib.dump(pipeline, versioned_path)

    # Maintain a configured latest-model artifact.
    joblib.dump(pipeline, artifact_path)

    # Verify that persistence preserves model predictions.
    restored = joblib.load(versioned_path)

    restored_probabilities = restored.predict_proba(
        X_val
    )[:, positive_index]

    if not np.allclose(
        probabilities,
        restored_probabilities,
    ):
        raise RuntimeError("Saved model verification failed")

    result = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": name,
        "random_seed": seed,
        "training_customers": len(X_train),
        "validation_customers": len(X_val),
        "cv_folds": cv_settings["n_splits"],
        "cv_roc_auc_mean": float(scores.mean()),
        "cv_roc_auc_std": float(scores.std()),
        **metrics,
        "cv_seconds": cv_seconds,
        "training_seconds": training_seconds,
        "parameters": json.dumps(
            pipeline.named_steps["model"].get_params(),
            sort_keys=True,
        ),
        "artifact_path": versioned_path.name,
    }

    log_path = log_experiment(result)

    logger.info("Experiment logged: %s", log_path)

    logger.info(
        "%s validation ROC-AUC: %.4f | Recall: %.4f",
        name,
        metrics["roc_auc"],
        metrics["recall"],
    )

    return result


def run_baseline_training() -> pd.DataFrame:
    """Execute the Day 6 baseline training workflow."""

    configure_logging()

    logger.info("Starting baseline model training")

    dataset = load_model_dataset()

    transactions = load_interim_dataset(
        "customer_transactions"
    )

    dataset = attach_customer_country(
        dataset,
        transactions,
    )

    splits = split_dataset(dataset)

    save_split_manifest(splits)

    X_train, y_train = get_model_inputs(
        splits["train"]
    )

    X_val, y_val = get_model_inputs(
        splits["validation"]
    )

    models = {
        "logistic_regression": build_logistic_regression(),
        "decision_tree": build_decision_tree(),
    }

    results = []

    for name, pipeline in models.items():

        result = train_and_evaluate(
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
        "training_seconds",
    ]

    print("\nBASELINE MODEL COMPARISON\n")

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

    logger.info("Baseline model training completed")

    return comparison


if __name__ == "__main__":
    try:
        run_baseline_training()
    except Exception:
        logger.exception("Baseline training failed")
        raise