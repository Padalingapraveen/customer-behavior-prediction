
"""Leakage-safe dataset preparation for PyTorch churn models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline

from src.data.interim_loader import load_interim_dataset
from src.models.dataset import load_model_dataset
from src.models.ensemble_pipeline import verify_split_manifest
from src.models.preprocessing import (
    attach_customer_country,
    build_preprocessor,
    get_model_inputs,
)
from src.models.splitter import split_dataset
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ANNPartition:
    """Store prepared features, labels and customer identifiers."""

    features: torch.Tensor
    labels: torch.Tensor
    customer_ids: tuple

    @property
    def input_dim(self) -> int:
        """Return the transformed feature count."""
        return self.features.shape[1]

    def __len__(self) -> int:
        """Return the number of customers."""
        return self.features.shape[0]


@dataclass
class ANNPreparedData:
    """Store training and validation data with fitted preprocessing."""

    train: ANNPartition
    validation: ANNPartition
    preprocessor: Pipeline


def to_feature_tensor(
    features: np.ndarray,
) -> torch.Tensor:
    """Convert finite numerical features to float32 tensors."""

    array = np.asarray(features, dtype=np.float32)

    if array.ndim != 2:
        raise ValueError(
            "Features must be two-dimensional"
        )

    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(
            "Feature array cannot be empty"
        )

    if not np.isfinite(array).all():
        raise ValueError(
            "Features contain non-finite values"
        )

    return torch.from_numpy(
        np.ascontiguousarray(array).copy()
    )


def to_label_tensor(
    labels: pd.Series | np.ndarray,
) -> torch.Tensor:
    """Convert binary churn labels to float32 tensors."""

    array = np.asarray(labels)

    if array.ndim != 1:
        raise ValueError(
            "Labels must be one-dimensional"
        )

    if len(array) == 0:
        raise ValueError(
            "Labels cannot be empty"
        )

    if not np.isin(array, [0, 1]).all():
        raise ValueError(
            "Labels must be binary"
        )

    return torch.from_numpy(
        array.astype(np.float32, copy=True)
    )


def validate_ann_frame(
    frame: pd.DataFrame,
) -> None:
    """Validate customer identifiers and churn labels."""

    required = {
        "customer_id",
        "prediction_date",
        "churn_label",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Customer partition cannot be empty"
        )

    if frame[
        ["customer_id", "prediction_date"]
    ].isna().any().any():
        raise ValueError(
            "Missing customer identifiers"
        )

    if frame["customer_id"].duplicated().any():
        raise ValueError(
            "Duplicate customers in partition"
        )

    if not frame["churn_label"].isin([0, 1]).all():
        raise ValueError(
            "Invalid churn labels"
        )

    if frame["churn_label"].nunique() != 2:
        raise ValueError(
            "Both churn classes are required"
        )


def validate_partition_pair(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    """Ensure training and validation customers are disjoint."""

    validate_ann_frame(train)
    validate_ann_frame(validation)

    train_ids = set(train["customer_id"])
    validation_ids = set(validation["customer_id"])

    if train_ids & validation_ids:
        raise ValueError(
            "Customer leakage between ANN partitions"
        )


def create_ann_partition(
    transformed_features: np.ndarray,
    labels: pd.Series,
    customer_ids: pd.Series,
) -> ANNPartition:
    """Create a validated tensor-based customer partition."""

    features = to_feature_tensor(
        transformed_features
    )

    targets = to_label_tensor(labels)

    if not (
        len(features)
        == len(targets)
        == len(customer_ids)
    ):
        raise ValueError(
            "Feature, label and customer counts differ"
        )

    if not labels.index.equals(customer_ids.index):
        raise ValueError(
            "Label and customer indices do not match"
        )

    if customer_ids.isna().any():
        raise ValueError(
            "Missing customer identifiers"
        )

    if customer_ids.duplicated().any():
        raise ValueError(
            "Duplicate customer identifiers"
        )

    return ANNPartition(
        features=features,
        labels=targets,
        customer_ids=tuple(customer_ids.tolist()),
    )


def prepare_ann_partitions(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> ANNPreparedData:
    """Fit preprocessing exclusively on supplied training customers."""

    validate_partition_pair(train, validation)

    X_train, y_train = get_model_inputs(train)

    X_validation, y_validation = get_model_inputs(
        validation
    )

    if not X_train.index.equals(y_train.index):
        raise ValueError(
            "Training feature and label indices differ"
        )

    if not X_validation.index.equals(
        y_validation.index
    ):
        raise ValueError(
            "Validation feature and label indices differ"
        )

    if X_train.columns.tolist() != (
        X_validation.columns.tolist()
    ):
        raise ValueError(
            "Training and validation schemas differ"
        )

    excluded = {
        "customer_id",
        "prediction_date",
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    }

    leaked = excluded & set(X_train.columns)

    if leaked:
        raise ValueError(
            f"Target or identifier leakage: {sorted(leaked)}"
        )

    preprocessor = build_preprocessor(
        scale_numeric=True
    )

    # Learn all preprocessing statistics from training only.
    transformed_train = preprocessor.fit_transform(
        X_train,
        y_train,
    )

    # Reuse training statistics without fitting again.
    transformed_validation = preprocessor.transform(
        X_validation
    )

    train_partition = create_ann_partition(
        transformed_train,
        y_train,
        train["customer_id"],
    )

    validation_partition = create_ann_partition(
        transformed_validation,
        y_validation,
        validation["customer_id"],
    )

    if train_partition.input_dim != (
        validation_partition.input_dim
    ):
        raise ValueError(
            "Transformed feature dimensions differ"
        )

    logger.info(
        "ANN training data prepared: %d customers, %d features",
        len(train_partition),
        train_partition.input_dim,
    )

    logger.info(
        "ANN validation data prepared: %d customers, %d features",
        len(validation_partition),
        validation_partition.input_dim,
    )

    return ANNPreparedData(
        train=train_partition,
        validation=validation_partition,
        preprocessor=preprocessor,
    )


def load_ann_training_frames() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load verified training and validation customer frames."""

    dataset = load_model_dataset()

    transactions = load_interim_dataset(
        "customer_transactions"
    )

    dataset = attach_customer_country(
        dataset,
        transactions,
    )

    splits = split_dataset(dataset)

    # Verify existing assignments without rewriting the manifest.
    verify_split_manifest(splits)

    train = splits["train"].copy()
    validation = splits["validation"].copy()

    validate_partition_pair(train, validation)

    logger.info(
        "Existing customer split manifest verified"
    )

    logger.info(
        "Independent test partition reserved: %d customers",
        len(splits["test"]),
    )

    return train, validation


def load_ann_data() -> ANNPreparedData:
    """Prepare ANN inputs using existing customer partitions."""

    train, validation = load_ann_training_frames()

    return prepare_ann_partitions(
        train,
        validation,
    )
