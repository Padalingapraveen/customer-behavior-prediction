"""Load and validate historical customer segmentation data."""

import numpy as np
import pandas as pd

from src.models.dataset import (
    KEY_COLUMNS,
    TARGET_COLUMNS,
    get_predictor_columns,
)
from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_segmentation_columns() -> list[str]:
    """Return validated segmentation feature names."""

    config = load_config()

    settings = config["segmentation"]

    columns = settings["features"]

    if not isinstance(columns, list) or not columns:
        raise ValueError(
            "Segmentation features must be a non-empty list"
        )

    if not all(isinstance(column, str) for column in columns):
        raise ValueError(
            "Segmentation feature names must be strings"
        )

    if len(columns) != len(set(columns)):
        raise ValueError(
            "Duplicate segmentation features"
        )

    approved = set(get_predictor_columns())

    invalid = set(columns) - approved

    if invalid:
        raise ValueError(
            f"Invalid segmentation features: {sorted(invalid)}"
        )

    return columns.copy()


def validate_segmentation_dataset(
    dataset: pd.DataFrame,
) -> None:
    """Validate historical customer features for clustering."""

    if dataset.empty:
        raise ValueError(
            "Segmentation dataset is empty"
        )

    if dataset.columns.duplicated().any():
        raise ValueError(
            "Duplicate dataset columns"
        )

    leaked = set(TARGET_COLUMNS) & set(dataset.columns)

    if leaked:
        raise ValueError(
            f"Target leakage detected: {sorted(leaked)}"
        )

    predictors = get_predictor_columns()

    required = KEY_COLUMNS + predictors

    missing = set(required) - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Missing segmentation columns: {sorted(missing)}"
        )

    if dataset[KEY_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing customer identifiers or prediction dates"
        )

    if dataset["customer_id"].duplicated().any():
        raise ValueError(
            "Duplicate customer identifiers"
        )

    dates = pd.to_datetime(
        dataset["prediction_date"],
        errors="raise",
    )

    if dates.isna().any():
        raise ValueError(
            "Missing prediction dates"
        )

    if dates.nunique() != 1:
        raise ValueError(
            "Expected a single prediction date"
        )

    numeric = dataset[predictors].apply(
        pd.to_numeric,
        errors="raise",
    )

    if not np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Segmentation predictors contain non-finite values"
        )

    logger.info(
        "Segmentation dataset validation passed"
    )


def load_segmentation_dataset() -> pd.DataFrame:
    """Load historical features without future target data."""

    config = load_config()

    directory = get_project_path(
        config["paths"]["processed_data"]
    )

    filename = config["features"]["output"][
        "advanced_customer_features"
    ]

    path = directory / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Segmentation dataset missing: {path}"
        )

    logger.info(
        "Loading segmentation dataset: %s",
        path,
    )

    dataset = pd.read_csv(path)

    validate_segmentation_dataset(dataset)

    dataset["prediction_date"] = pd.to_datetime(
        dataset["prediction_date"],
        errors="raise",
    )

    predictors = get_predictor_columns()

    dataset = dataset[
        KEY_COLUMNS + predictors
    ].copy()

    dataset[predictors] = dataset[predictors].apply(
        pd.to_numeric,
        errors="raise",
    )

    dataset = dataset.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    logger.info(
        "Segmentation dataset loaded: %d rows, %d columns",
        *dataset.shape,
    )

    return dataset


def get_segmentation_inputs(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """Extract configured numerical clustering features."""

    validate_segmentation_dataset(dataset)

    columns = get_segmentation_columns()

    X = dataset[columns].apply(
        pd.to_numeric,
        errors="raise",
    ).astype(float)

    return X.copy()