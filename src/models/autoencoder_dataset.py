"""Leakage-safe historical dataset loading for anomaly detection."""

from dataclasses import dataclass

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


@dataclass
class AutoencoderRawData:
    """Store historical training and validation customer features."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test_customer_count: int


def get_autoencoder_features() -> list[str]:
    """Return validated historical autoencoder feature names."""

    config = load_config()

    features = config["modeling"]["autoencoder"]["features"]

    if not isinstance(features, list) or not features:
        raise ValueError(
            "Autoencoder features must be a non-empty list"
        )

    if any(
        not isinstance(feature, str) or not feature.strip()
        for feature in features
    ):
        raise ValueError("Invalid autoencoder feature name")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate autoencoder features")

    excluded = set(KEY_COLUMNS + TARGET_COLUMNS)

    if excluded.intersection(features):
        raise ValueError(
            "Target or identifier leakage in autoencoder features"
        )

    approved = set(get_predictor_columns())

    unknown = set(features) - approved

    if unknown:
        raise ValueError(
            f"Unknown historical features: {sorted(unknown)}"
        )

    return features.copy()


def get_log_features() -> list[str]:
    """Return validated features requiring logarithmic transformation."""

    config = load_config()

    features = get_autoencoder_features()

    log_features = config["modeling"]["autoencoder"][
        "log_transform"
    ]

    if not isinstance(log_features, list):
        raise ValueError("Log features must be a list")

    if any(
        not isinstance(feature, str)
        for feature in log_features
    ):
        raise ValueError("Invalid log feature name")

    if len(log_features) != len(set(log_features)):
        raise ValueError("Duplicate log features")

    if not set(log_features).issubset(features):
        raise ValueError(
            "Log features must belong to autoencoder features"
        )

    return log_features.copy()


def normalize_customer_keys(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and normalize historical customer identifiers."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if frame.empty:
        raise ValueError("Customer dataset cannot be empty")

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate dataset columns")

    missing = set(KEY_COLUMNS) - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing customer keys: {sorted(missing)}"
        )

    result = frame.copy(deep=True)

    if result[KEY_COLUMNS].isna().any().any():
        raise ValueError("Missing customer identifiers")

    customer_ids = pd.to_numeric(
        result["customer_id"],
        errors="raise",
    )

    values = customer_ids.to_numpy(dtype=np.float64)

    if (
        not np.isfinite(values).all()
        or (values <= 0).any()
        or (values != np.floor(values)).any()
        or (values >= 2**63).any()
    ):
        raise ValueError("Invalid customer identifiers")

    result["customer_id"] = customer_ids.astype("int64")

    result["prediction_date"] = pd.to_datetime(
        result["prediction_date"],
        errors="raise",
    )

    config = load_config()

    cutoff = pd.Timestamp(
        config["features"]["prediction_date"]
    )

    if not result["prediction_date"].eq(cutoff).all():
        raise ValueError("Unexpected prediction date")

    if result["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer identifiers")

    return result


def validate_autoencoder_frame(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Validate historical inputs and exclude supervised targets."""

    result = normalize_customer_keys(frame)

    features = get_autoencoder_features()

    required = KEY_COLUMNS + features

    missing = set(required) - set(result.columns)

    if missing:
        raise ValueError(
            f"Missing autoencoder features: {sorted(missing)}"
        )

    leaked = set(TARGET_COLUMNS).intersection(
        result.columns
    )

    if leaked:
        raise ValueError(
            f"Target leakage detected: {sorted(leaked)}"
        )

    result = result[required].copy()

    numeric = result[features].apply(
        pd.to_numeric,
        errors="raise",
    ).astype(np.float64)

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(
            "Autoencoder features contain non-finite values"
        )

    log_features = get_log_features()

    if log_features and (
        numeric[log_features] < 0
    ).any().any():
        raise ValueError(
            "Negative values found in log-transform features"
        )

    result[features] = numeric

    return result.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)


def validate_autoencoder_manifest(
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    """Validate existing customer partition assignments."""

    result = normalize_customer_keys(manifest)

    required = KEY_COLUMNS + ["split"]

    if set(result.columns) != set(required):
        raise ValueError("Invalid split manifest schema")

    allowed = {"train", "validation", "test"}

    if not result["split"].isin(allowed).all():
        raise ValueError("Invalid customer split assignment")

    if set(result["split"]) != allowed:
        raise ValueError(
            "All three customer partitions are required"
        )

    return result[required].sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)


def prepare_autoencoder_frames(
    features: pd.DataFrame,
    manifest: pd.DataFrame,
) -> AutoencoderRawData:
    """Select historical training and validation customers."""

    historical = normalize_customer_keys(features)

    assignments = validate_autoencoder_manifest(manifest)

    feature_keys = pd.MultiIndex.from_frame(
        historical[KEY_COLUMNS]
    )

    manifest_keys = pd.MultiIndex.from_frame(
        assignments[KEY_COLUMNS]
    )

    if set(feature_keys) != set(manifest_keys):
        raise ValueError(
            "Historical features and split manifest keys differ"
        )

    leaked = set(TARGET_COLUMNS).intersection(
        historical.columns
    )

    if leaked:
        raise ValueError(
            f"Target leakage detected: {sorted(leaked)}"
        )

    required = KEY_COLUMNS + get_autoencoder_features()

    missing = set(required) - set(historical.columns)

    if missing:
        raise ValueError(
            f"Missing autoencoder features: {sorted(missing)}"
        )

    train_keys = assignments.loc[
        assignments["split"].eq("train"),
        KEY_COLUMNS,
    ]

    validation_keys = assignments.loc[
        assignments["split"].eq("validation"),
        KEY_COLUMNS,
    ]

    train = train_keys.merge(
        historical[required],
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    validation = validation_keys.merge(
        historical[required],
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    train = validate_autoencoder_frame(train)

    validation = validate_autoencoder_frame(validation)

    train_ids = set(train["customer_id"])

    validation_ids = set(validation["customer_id"])

    if train_ids.intersection(validation_ids):
        raise ValueError(
            "Customer leakage between autoencoder partitions"
        )

    test_customer_count = int(
        assignments["split"].eq("test").sum()
    )

    if (
        len(train)
        + len(validation)
        + test_customer_count
        != len(historical)
    ):
        raise ValueError("Customer partition count mismatch")

    logger.info(
        "Autoencoder training customers: %d",
        len(train),
    )

    logger.info(
        "Autoencoder validation customers: %d",
        len(validation),
    )

    logger.info(
        "Independent test customers reserved: %d",
        test_customer_count,
    )

    return AutoencoderRawData(
        train=train,
        validation=validation,
        test_customer_count=test_customer_count,
    )


def load_autoencoder_raw_data() -> AutoencoderRawData:
    """Load historical features using existing partition assignments."""

    config = load_config()

    directory = get_project_path(
        config["paths"]["processed_data"]
    )

    features_path = directory / config["features"]["output"][
        "advanced_customer_features"
    ]

    manifest_path = directory / config["modeling"]["output"][
        "split_manifest"
    ]

    for path in (features_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required autoencoder dataset missing: {path}"
            )

    features = pd.read_csv(features_path)

    manifest = pd.read_csv(manifest_path)

    return prepare_autoencoder_frames(
        features,
        manifest,
    )