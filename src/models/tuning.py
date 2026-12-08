"""Training-only hyperparameter optimization."""

from typing import Any

import pandas as pd
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_search_space(
    model_name: str,
) -> dict[str, list[Any]]:
    """Return configured pipeline hyperparameter candidates."""

    config = load_config()

    settings = config["modeling"]["tuning"]

    if model_name not in {
        "random_forest",
        "xgboost",
        "lightgbm",
        "knn",
    }:
        raise ValueError(
            f"Unsupported tuning model: {model_name}"
        )

    parameters = settings[model_name]

    if not parameters:
        raise ValueError("Empty hyperparameter search space")

    return {
        f"model__{name}": values
        for name, values in parameters.items()
    }


def build_cross_validator() -> StratifiedKFold:
    """Create reproducible stratified cross-validation."""

    config = load_config()

    settings = config["modeling"]["cross_validation"]

    seed = config["project"]["random_seed"]

    return StratifiedKFold(
        n_splits=settings["n_splits"],
        shuffle=settings["shuffle"],
        random_state=(
            seed if settings["shuffle"] else None
        ),
    )


def tune_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomizedSearchCV:
    """Optimize a classifier using training customers only."""

    config = load_config()

    settings = config["modeling"]["tuning"]

    search_space = get_search_space(model_name)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_space,
        n_iter=settings["n_iter"],
        scoring=settings["scoring"],
        cv=build_cross_validator(),
        random_state=config["project"]["random_seed"],
        n_jobs=settings["n_jobs"],
        refit=True,
        return_train_score=True,
        error_score="raise",
        verbose=1,
    )

    logger.info(
        "Starting hyperparameter optimization: %s",
        model_name,
    )

    search.fit(X_train, y_train)

    logger.info(
        "%s best CV ROC-AUC: %.4f",
        model_name,
        search.best_score_,
    )

    logger.info(
        "%s best parameters: %s",
        model_name,
        search.best_params_,
    )

    return search