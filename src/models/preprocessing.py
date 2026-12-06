"""Leakage-safe preprocessing for customer prediction models."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.features.advanced_features import engagement_score
from src.features.temporal import historical_transactions
from src.models.dataset import get_predictor_columns
from src.utils.config import load_config

RFM_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary_total",
]


def attach_customer_country(
    dataset: pd.DataFrame,
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the most recent historical purchase country."""

    if dataset.empty:
        raise ValueError("Customer dataset is empty")

    if dataset["prediction_date"].nunique() != 1:
        raise ValueError("Expected a single prediction date")

    if dataset["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer identifiers")

    cutoff = dataset["prediction_date"].iloc[0]

    history = historical_transactions(
        transactions,
        cutoff,
    )

    purchases = history.loc[
        history["transaction_type"].eq("purchase")
        & history["customer_id"].isin(dataset["customer_id"])
    ].copy()

    purchases = purchases.dropna(
        subset=["customer_id", "country"]
    )

    purchases = purchases.sort_values(
        ["invoice_date", "invoice", "country"],
        kind="stable",
    )

    latest = purchases.drop_duplicates(
        subset=["customer_id"],
        keep="last",
    )

    country_mapping = latest.set_index(
        "customer_id"
    )["country"]

    result = dataset.copy()

    result["country"] = result["customer_id"].map(
        country_mapping
    )

    if result["country"].isna().any():
        raise ValueError(
            "Historical country missing for one or more customers"
        )

    result["country"] = result["country"].astype(str)

    return result


class EngagementTransformer(BaseEstimator, TransformerMixin):
    """Recalculate engagement using a fitted training reference."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.weights = weights

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
    ) -> "EngagementTransformer":
        """Store the reference distribution from training data."""

        self._validate_input(X)

        if self.weights is None:
            config = load_config()
            weights = config["features"]["engagement"]
        else:
            weights = self.weights

        self.weights_ = dict(weights)

        self.reference_ = X[RFM_COLUMNS].copy(
            deep=True
        )

        # Validate the configured weights and reference.
        engagement_score(
            self.reference_,
            self.reference_,
            self.weights_,
        )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object,
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform customers using the fitted reference only."""

        check_is_fitted(
            self,
            ["reference_", "weights_"],
        )

        self._validate_input(X)

        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Input feature columns have changed")

        result = X.copy()

        result["engagement_score"] = engagement_score(
            result,
            self.reference_,
            self.weights_,
        )

        return result

    def get_feature_names_out(
        self,
        input_features: Any = None,
    ) -> np.ndarray:
        """Return the unchanged input feature names."""

        check_is_fitted(self, "feature_names_in_")

        if input_features is not None:
            if list(input_features) != list(self.feature_names_in_):
                raise ValueError("Input feature names do not match")

        return self.feature_names_in_.copy()

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        """Validate the required RFM inputs."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if X.empty:
            raise ValueError("Input dataset is empty")

        required = RFM_COLUMNS + ["engagement_score"]

        missing = set(required) - set(X.columns)

        if missing:
            raise ValueError(
                f"Missing engagement columns: {sorted(missing)}"
            )

        if not np.isfinite(
            X[RFM_COLUMNS].to_numpy(dtype=float)
        ).all():
            raise ValueError("Invalid RFM values")


def get_model_inputs(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return historical numerical and categorical predictors."""

    predictors = get_predictor_columns() + ["country"]

    missing = set(predictors) - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing model predictors: {sorted(missing)}"
        )

    X = dataset[predictors].copy()

    if X.isna().any().any():
        raise ValueError("Model inputs contain missing values")

    if not dataset["churn_label"].isin([0, 1]).all():
        raise ValueError("Invalid churn labels")

    y = dataset["churn_label"].astype(int).copy()

    return X, y


def build_preprocessor(
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a reusable leakage-safe preprocessing pipeline."""

    config = load_config()

    numerical_columns = get_predictor_columns()

    numeric_transformer = (
        StandardScaler()
        if scale_numeric
        else "passthrough"
    )

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                numerical_columns,
            ),
            (
                "country",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["country"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    engagement_transformer = EngagementTransformer(
        weights=config["features"]["engagement"],
    )

    return Pipeline(
        steps=[
            ("engagement", engagement_transformer),
            ("columns", column_transformer),
        ]
    )