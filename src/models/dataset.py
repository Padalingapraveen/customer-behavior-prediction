"""Prepare and validate supervised machine learning datasets."""

import numpy as np
import pandas as pd

from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

KEY_COLUMNS = ["customer_id", "prediction_date"]

TARGET_COLUMNS = [
    "churn_label",
    "future_clv",
    "next_purchase_days",
    "next_purchase_category",
]

BASE_PREDICTORS = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_average",
    "historical_clv",
    "average_basket_size",
    "purchase_frequency_trend",
    "purchase_gap_variance",
    "return_rate",
    "seasonal_concentration",
    "discount_sensitivity",
    "engagement_score",
]


def get_predictor_columns() -> list[str]:
    """Return the approved historical predictor columns."""
    config = load_config()
    categories = config["features"]["categories"]

    names = categories["priority"] + [categories["fallback"]]

    return BASE_PREDICTORS + [
        f"affinity_{name}" for name in names
    ]


def validate_model_dataset(
    features: pd.DataFrame,
    targets: pd.DataFrame,
) -> None:
    """Validate feature and target datasets before merging."""
    predictors = get_predictor_columns()

    required_features = KEY_COLUMNS + predictors
    required_targets = KEY_COLUMNS + TARGET_COLUMNS

    if features.empty or targets.empty:
        raise ValueError("Feature or target dataset is empty")

    missing_features = set(required_features) - set(features.columns)
    missing_targets = set(required_targets) - set(targets.columns)

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {sorted(missing_features)}"
        )

    if missing_targets:
        raise ValueError(
            f"Missing target columns: {sorted(missing_targets)}"
        )

    for name, frame in [
        ("Features", features),
        ("Targets", targets),
    ]:
        if frame[KEY_COLUMNS].isna().any().any():
            raise ValueError(f"{name} contains missing identifiers")

        if frame.duplicated(KEY_COLUMNS).any():
            raise ValueError(f"{name} contains duplicate customer keys")

        if frame["customer_id"].duplicated().any():
            raise ValueError(f"{name} contains repeated customers")

    leaked_columns = set(TARGET_COLUMNS) & set(features.columns)

    if leaked_columns:
        raise ValueError(
            f"Target leakage detected: {sorted(leaked_columns)}"
        )

    numeric_features = features[predictors].apply(
        pd.to_numeric,
        errors="raise",
    )

    if not np.isfinite(numeric_features.to_numpy()).all():
        raise ValueError("Predictors contain missing or infinite values")

    if not targets["churn_label"].isin([0, 1]).all():
        raise ValueError("Churn labels must be binary")

    if targets["churn_label"].nunique() != 2:
        raise ValueError("Both churn classes must be present")

    feature_keys = pd.MultiIndex.from_frame(features[KEY_COLUMNS])
    target_keys = pd.MultiIndex.from_frame(targets[KEY_COLUMNS])

    if set(feature_keys) != set(target_keys):
        raise ValueError("Feature and target customer keys do not match")

    logger.info("Supervised dataset validation passed")


def merge_model_dataset(
    features: pd.DataFrame,
    targets: pd.DataFrame,
) -> pd.DataFrame:
    """Merge validated features and targets one-to-one."""
    features = features.copy()
    targets = targets.copy()

    for frame in (features, targets):
        frame["prediction_date"] = pd.to_datetime(
            frame["prediction_date"],
            errors="raise",
        )

    validate_model_dataset(features, targets)

    predictors = get_predictor_columns()

    dataset = features[KEY_COLUMNS + predictors].merge(
        targets[KEY_COLUMNS + TARGET_COLUMNS],
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    dataset = dataset.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    logger.info(
        "Supervised dataset created: %d rows, %d columns",
        *dataset.shape,
    )

    return dataset


def load_model_dataset() -> pd.DataFrame:
    """Load processed features and targets from configured paths."""
    config = load_config()

    directory = get_project_path(
        config["paths"]["processed_data"]
    )

    output = config["features"]["output"]

    features_path = directory / output["advanced_customer_features"]
    targets_path = directory / output["customer_targets"]

    for path in (features_path, targets_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset missing: {path}")

    features = pd.read_csv(features_path)
    targets = pd.read_csv(targets_path)

    return merge_model_dataset(features, targets)


def get_churn_inputs(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate historical predictors and binary churn labels."""
    predictors = get_predictor_columns()

    X = dataset[predictors].copy()
    y = dataset["churn_label"].astype(int).copy()

    return X, y