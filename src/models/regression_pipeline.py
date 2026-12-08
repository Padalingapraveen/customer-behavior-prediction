"""Train, evaluate and persist the CLV regression model."""

import json
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.data.interim_loader import load_interim_dataset
from src.models.clv_regression import build_clv_regressor
from src.models.dataset import load_model_dataset
from src.models.ensemble_pipeline import verify_split_manifest
from src.models.preprocessing import attach_customer_country
from src.models.regression_dataset import get_regression_inputs
from src.models.regression_logger import log_regression_experiment
from src.models.regression_metrics import evaluate_regression
from src.models.splitter import split_dataset
from src.utils.config import get_project_path, load_config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def build_regression_cross_validator() -> KFold:
    """Create reproducible regression cross-validation."""

    config = load_config()

    settings = config["modeling"][
        "regression_cross_validation"
    ]

    seed = config["project"]["random_seed"]

    return KFold(
        n_splits=settings["n_splits"],
        shuffle=settings["shuffle"],
        random_state=(
            seed if settings["shuffle"] else None
        ),
    )


def train_and_evaluate_regression(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Cross-validate, train and evaluate a CLV regressor."""

    config = load_config()

    settings = config["modeling"]

    seed = config["project"]["random_seed"]

    cv_settings = settings[
        "regression_cross_validation"
    ]

    estimator = pipeline.named_steps["model"]

    algorithm = type(estimator).__name__

    cv = build_regression_cross_validator()

    logger.info(
        "Starting regression cross-validation: %s | algorithm=%s",
        name,
        algorithm,
    )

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

    if not np.isfinite(scores).all():
        raise ValueError(
            "Regression CV produced non-finite scores"
        )

    logger.info(
        "%s CV R2: %.4f +/- %.4f",
        name,
        scores.mean(),
        scores.std(),
    )

    # Fit only on the training partition.
    start = perf_counter()

    pipeline.fit(X_train, y_train)

    training_seconds = perf_counter() - start

    # Evaluate only on validation customers.
    predictions = pipeline.predict(X_val)

    metrics = evaluate_regression(
        y_val.to_numpy(),
        predictions,
    )

    directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiment_id = uuid4().hex

    filename = settings["output"][name]

    artifact_path = directory / filename

    versioned_path = directory / (
        f"{artifact_path.stem}_{experiment_id}"
        f"{artifact_path.suffix}"
    )

    # Preserve a separate artifact for every experiment.
    joblib.dump(
        pipeline,
        versioned_path,
    )

    restored = joblib.load(versioned_path)

    restored_predictions = restored.predict(X_val)

    if not np.allclose(
        predictions,
        restored_predictions,
    ):
        raise RuntimeError(
            "Saved regression model verification failed"
        )

    # Update latest artifact after verification.
    joblib.dump(
        restored,
        artifact_path,
    )

    parameters = estimator.get_params(deep=False)

    # Record estimator identity without changing CSV schema.
    parameters["algorithm"] = algorithm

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
        "cv_r2_mean": float(scores.mean()),
        "cv_r2_std": float(scores.std()),
        **metrics,
        "cv_seconds": cv_seconds,
        "training_seconds": training_seconds,
        "parameters": json.dumps(
            parameters,
            sort_keys=True,
        ),
        "artifact_path": versioned_path.name,
    }

    log_path = log_regression_experiment(result)

    logger.info(
        "Regression experiment logged: %s",
        log_path,
    )

    logger.info(
        "%s validation MAE: %.4f | RMSE: %.4f | R2: %.4f",
        name,
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
    )

    return result


def run_regression_training() -> pd.DataFrame:
    """Execute the Day 8 CLV regression workflow."""

    configure_logging()

    logger.info("Starting CLV regression training")

    dataset = load_model_dataset()

    transactions = load_interim_dataset(
        "customer_transactions"
    )

    dataset = attach_customer_country(
        dataset,
        transactions,
    )

    splits = split_dataset(dataset)

    verify_split_manifest(splits)

    X_train, y_train = get_regression_inputs(
        splits["train"]
    )

    X_val, y_val = get_regression_inputs(
        splits["validation"]
    )

    result = train_and_evaluate_regression(
        "clv_regression",
        build_clv_regressor(),
        X_train,
        y_train,
        X_val,
        y_val,
    )

    comparison = pd.DataFrame([result])

    columns = [
        "model_name",
        "cv_r2_mean",
        "cv_r2_std",
        "mae",
        "rmse",
        "r2",
        "cv_seconds",
        "training_seconds",
    ]

    print("\nCLV REGRESSION PERFORMANCE\n")

    parameters = json.loads(result["parameters"])

    print(f"Algorithm: {parameters['algorithm']}\n")

    print(
        comparison[columns].round(4).to_string(
            index=False
        )
    )

    target = load_config()["modeling"][
        "performance_targets"
    ]["clv_r2"]

    passed = result["r2"] >= target

    print("\nVALIDATION PERFORMANCE TARGET\n")

    print(f"Required R2: {target:.4f}")

    print(f"Actual R2: {result['r2']:.4f}")

    print(
        f"Status: {'PASS' if passed else 'BELOW TARGET'}"
    )

    logger.info("CLV regression training completed")

    return comparison


if __name__ == "__main__":
    try:
        run_regression_training()
    except Exception:
        logger.exception("CLV regression training failed")
        raise