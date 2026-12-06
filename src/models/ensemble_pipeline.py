"""Tune, evaluate and persist ensemble churn classifiers."""

import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.interim_loader import load_interim_dataset
from src.models.dataset import KEY_COLUMNS, load_model_dataset
from src.models.experiment_logger import log_experiment
from src.models.metrics import evaluate_classification
from src.models.preprocessing import (
    attach_customer_country,
    get_model_inputs,
)
from src.models.random_forest import build_random_forest
from src.models.splitter import split_dataset
from src.models.tuning import tune_model
from src.models.xgboost_model import build_xgboost
from src.utils.config import get_project_path, load_config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def verify_split_manifest(
    splits: dict[str, pd.DataFrame],
) -> None:
    """Verify that customer assignments match the saved manifest."""

    config = load_config()

    directory = get_project_path(
        config["paths"]["processed_data"]
    )

    path = directory / config["modeling"]["output"][
        "split_manifest"
    ]

    if not path.is_file():
        raise FileNotFoundError(
            f"Original split manifest not found: {path}"
        )

    saved = pd.read_csv(
        path,
        parse_dates=["prediction_date"],
    )

    current = pd.concat(
        [
            frame[KEY_COLUMNS].assign(split=name)
            for name, frame in splits.items()
        ],
        ignore_index=True,
    )

    required = KEY_COLUMNS + ["split"]

    if set(saved.columns) != set(required):
        raise ValueError("Invalid split manifest schema")

    saved = (
        saved[required]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    current = (
        current[required]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    try:
        pd.testing.assert_frame_equal(
            saved,
            current,
            check_dtype=False,
        )
    except AssertionError as error:
        raise ValueError(
            "Customer split assignments have changed"
        ) from error

    logger.info("Original customer split manifest verified")


def tune_and_evaluate(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Tune an ensemble model and evaluate its fitted estimator."""

    config = load_config()

    settings = config["modeling"]

    seed = config["project"]["random_seed"]

    start = perf_counter()

    search = tune_model(
        name,
        pipeline,
        X_train,
        y_train,
    )

    total_search_seconds = perf_counter() - start

    training_seconds = float(search.refit_time_)

    cv_seconds = max(
        0.0,
        total_search_seconds - training_seconds,
    )

    # RandomizedSearchCV has already refitted this estimator.
    best_model = search.best_estimator_

    best_index = search.best_index_

    cv_mean = float(
        search.cv_results_["mean_test_score"][best_index]
    )

    cv_std = float(
        search.cv_results_["std_test_score"][best_index]
    )

    positive_index = list(best_model.classes_).index(1)

    probabilities = best_model.predict_proba(
        X_val
    )[:, positive_index]

    metrics = evaluate_classification(
        y_val.to_numpy(),
        probabilities,
        threshold=settings["classification"][
            "probability_threshold"
        ],
    )

    # Prepare artifact directory.
    directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    directory.mkdir(parents=True, exist_ok=True)

    experiment_id = uuid4().hex

    filename = settings["output"][name]

    artifact_path = directory / filename

    versioned_path = directory / (
        f"{artifact_path.stem}_{experiment_id}"
        f"{artifact_path.suffix}"
    )

    # Capture selected parameters and tuning information.
    estimator = best_model.named_steps["model"]

    parameters = estimator.get_params(deep=False)

    parameters["tuning_best_params"] = search.best_params_

    parameters["tuning_candidates"] = len(
        search.cv_results_["params"]
    )

    parameters["tuning_scoring"] = settings["tuning"][
        "scoring"
    ]

    if name == "xgboost":
        parameters["best_iteration"] = (
            estimator.best_iteration_
        )

        parameters["best_n_estimators"] = (
            estimator.best_n_estimators_
        )

        parameters["early_stopping_best_score"] = (
            estimator.best_score_
        )

        parameters["internal_training_size"] = (
            estimator.internal_training_size_
        )

        parameters["internal_validation_size"] = (
            estimator.internal_validation_size_
        )

        logger.info(
            "XGBoost selected boosting rounds: %d",
            estimator.best_n_estimators_,
        )

    # Save and verify the versioned artifact.
    joblib.dump(best_model, versioned_path)

    restored = joblib.load(versioned_path)

    restored_probabilities = restored.predict_proba(
        X_val
    )[:, positive_index]

    if not np.allclose(
        probabilities,
        restored_probabilities,
    ):
        raise RuntimeError(
            "Saved ensemble model verification failed"
        )

    # Update the latest artifact after verification.
    joblib.dump(restored, artifact_path)

    result = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": name,
        "random_seed": seed,
        "training_customers": len(X_train),
        "validation_customers": len(X_val),
        "cv_folds": search.n_splits_,
        "cv_roc_auc_mean": cv_mean,
        "cv_roc_auc_std": cv_std,
        **metrics,
        "cv_seconds": cv_seconds,
        "training_seconds": training_seconds,
        "parameters": json.dumps(
            parameters,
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


def run_ensemble_training() -> pd.DataFrame:
    """Execute the Day 7 ensemble training workflow."""

    configure_logging()

    logger.info("Starting ensemble model training")

    dataset = load_model_dataset()

    transactions = load_interim_dataset(
        "customer_transactions"
    )

    dataset = attach_customer_country(
        dataset,
        transactions,
    )

    splits = split_dataset(dataset)

    # Do not overwrite the original Day 6 manifest.
    verify_split_manifest(splits)

    X_train, y_train = get_model_inputs(
        splits["train"]
    )

    X_val, y_val = get_model_inputs(
        splits["validation"]
    )

    models = {
        "random_forest": build_random_forest(),
        "xgboost": build_xgboost(),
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

    print("\nENSEMBLE MODEL COMPARISON\n")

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

    logger.info("Ensemble model training completed")

    return comparison


if __name__ == "__main__":
    try:
        run_ensemble_training()
    except Exception:
        logger.exception("Ensemble training failed")
        raise