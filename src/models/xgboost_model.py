"""Leakage-safe XGBoost classifier for customer churn."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


class EarlyStoppingXGBoost(ClassifierMixin, BaseEstimator):
    """XGBoost with internal validation and final training refit."""

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        objective: str = "binary:logistic",
        eval_metric: str = "auc",
        tree_method: str = "hist",
        early_stopping_rounds: int = 30,
        validation_size: float = 0.15,
        n_jobs: int = 1,
        random_state: int = 42,
    ) -> None:

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.eval_metric = eval_metric
        self.tree_method = tree_method
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_size = validation_size
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _build_model(
        self,
        n_estimators: int,
        early_stopping_rounds: int | None = None,
    ) -> XGBClassifier:
        """Construct an XGBoost classifier."""

        return XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            objective=self.objective,
            eval_metric=self.eval_metric,
            tree_method=self.tree_method,
            early_stopping_rounds=early_stopping_rounds,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbosity=0,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: Any,
    ) -> "EarlyStoppingXGBoost":
        """Select boosting rounds and refit on all supplied data."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if X.empty:
            raise ValueError("Training dataset is empty")

        labels = np.asarray(y)

        if labels.ndim != 1 or len(labels) != len(X):
            raise ValueError("Invalid training label dimensions")

        if not np.array_equal(
            np.unique(labels),
            np.array([0, 1]),
        ):
            raise ValueError("Both binary classes are required")

        if not 0 < self.validation_size < 1:
            raise ValueError("Invalid internal validation size")

        if self.n_estimators < 1:
            raise ValueError("Invalid number of estimators")

        if self.early_stopping_rounds < 1:
            raise ValueError("Invalid early stopping rounds")

        # Create an internal training-only validation partition.
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X,
            labels,
            test_size=self.validation_size,
            random_state=self.random_state,
            stratify=labels,
        )

        if len(np.unique(y_fit)) != 2:
            raise ValueError("Internal training requires both classes")

        if len(np.unique(y_stop)) != 2:
            raise ValueError("Early stopping requires both classes")

        # Fit preprocessing only on the internal training data.
        selection_preprocessor = build_preprocessor(
            scale_numeric=False
        )

        X_fit_transformed = (
            selection_preprocessor.fit_transform(X_fit)
        )

        X_stop_transformed = (
            selection_preprocessor.transform(X_stop)
        )

        # Train with early stopping.
        selection_model = self._build_model(
            n_estimators=self.n_estimators,
            early_stopping_rounds=self.early_stopping_rounds,
        )

        selection_model.fit(
            X_fit_transformed,
            y_fit,
            eval_set=[
                (X_stop_transformed, y_stop)
            ],
            verbose=False,
        )

        # XGBoost best_iteration uses zero-based indexing.
        self.best_iteration_ = int(
            selection_model.best_iteration
        )

        self.best_n_estimators_ = (
            self.best_iteration_ + 1
        )

        self.best_score_ = float(
            selection_model.best_score
        )

        self.early_stopping_history_ = (
            selection_model.evals_result()
        )

        self.internal_training_size_ = len(X_fit)
        self.internal_validation_size_ = len(X_stop)

        # Refit preprocessing using the complete supplied data.
        self.preprocessor_ = build_preprocessor(
            scale_numeric=False
        )

        X_transformed = (
            self.preprocessor_.fit_transform(X)
        )

        # Refit with the selected number of boosting rounds.
        self.model_ = self._build_model(
            n_estimators=self.best_n_estimators_,
            early_stopping_rounds=None,
        )

        self.model_.fit(
            X_transformed,
            labels,
            verbose=False,
        )

        self.classes_ = self.model_.classes_

        self.n_features_in_ = X.shape[1]

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object,
        )

        return self

    def predict_proba(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """Return probabilities using fitted preprocessing."""

        check_is_fitted(
            self,
            ["model_", "preprocessor_"],
        )

        transformed = self.preprocessor_.transform(X)

        return self.model_.predict_proba(transformed)

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """Return predicted customer churn classes."""

        probabilities = self.predict_proba(X)

        indices = np.argmax(probabilities, axis=1)

        return self.classes_[indices]


def build_xgboost() -> Pipeline:
    """Create the configured leakage-safe XGBoost pipeline."""

    config = load_config()

    settings = config["modeling"]["xgboost"]

    tuning = config["modeling"]["tuning"]

    model = EarlyStoppingXGBoost(
        **settings,
        validation_size=tuning[
            "early_stopping_validation_size"
        ],
        random_state=config["project"]["random_seed"],
    )

    return Pipeline(
        steps=[
            ("model", model),
        ]
    )