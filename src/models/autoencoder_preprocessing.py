"""Training-only preprocessing for autoencoder anomaly detection."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.models.autoencoder_dataset import (
    AutoencoderRawData,
    get_autoencoder_features,
    get_log_features,
    load_autoencoder_raw_data,
    validate_autoencoder_frame,
)
from src.utils.config import load_config


class AutoencoderPreprocessor:
    """Apply historical feature transformations and scaling."""

    def __init__(self) -> None:
        """Initialize an unfitted autoencoder preprocessor."""

        config = load_config()

        settings = config["modeling"]["autoencoder"]

        if settings["scaling"] != "standard":
            raise ValueError(
                "Unsupported autoencoder scaling method"
            )

        self.feature_names = tuple(
            get_autoencoder_features()
        )

        self.log_features = tuple(
            get_log_features()
        )

        self.scaler = StandardScaler()

    @property
    def input_dim(self) -> int:
        """Return the configured number of input features."""

        return len(self.feature_names)

    def _transform_raw(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """Validate inputs and apply logarithmic transformations."""

        validated = validate_autoencoder_frame(frame)

        if tuple(get_autoencoder_features()) != self.feature_names:
            raise ValueError(
                "Autoencoder feature configuration changed"
            )

        if tuple(get_log_features()) != self.log_features:
            raise ValueError(
                "Autoencoder log configuration changed"
            )

        # Preserve the original customer row order.
        validated = validated.set_index("customer_id")

        customer_ids = pd.to_numeric(
            frame["customer_id"],
            errors="raise",
        ).astype("int64")

        values = validated.loc[
            customer_ids.tolist(),
            list(self.feature_names),
        ].to_numpy(
            dtype=np.float64,
            copy=True,
        )

        for feature in self.log_features:

            index = self.feature_names.index(feature)

            values[:, index] = np.log1p(
                values[:, index]
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite transformed autoencoder features"
            )

        return values

    def fit(
        self,
        frame: pd.DataFrame,
    ) -> "AutoencoderPreprocessor":
        """Fit scaling statistics using training customers only."""

        values = self._transform_raw(frame)

        self.scaler.fit(values)

        self.training_customers_ = len(values)

        self.feature_names_ = self.feature_names

        return self

    def transform(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """Transform customers using existing training statistics."""

        check_is_fitted(
            self,
            attributes=[
                "training_customers_",
                "feature_names_",
            ],
        )

        check_is_fitted(self.scaler)

        values = self._transform_raw(frame)

        scaled = self.scaler.transform(values)

        with np.errstate(over="ignore", invalid="ignore"):
            scaled = scaled.astype(np.float32)

        if not np.isfinite(scaled).all():
            raise ValueError(
                "Non-finite standardized autoencoder features"
            )

        if scaled.shape != (
            len(frame),
            self.input_dim,
        ):
            raise ValueError(
                "Unexpected autoencoder feature dimensions"
            )

        return np.ascontiguousarray(scaled)

    def fit_transform(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """Fit training statistics and transform training inputs."""

        return self.fit(frame).transform(frame)


@dataclass
class AutoencoderPartition:
    """Store standardized features and aligned customer identifiers."""

    features: torch.Tensor
    customer_ids: tuple[int, ...]

    def __len__(self) -> int:
        """Return the number of customers."""

        return len(self.customer_ids)


@dataclass
class AutoencoderPreparedData:
    """Store prepared partitions and fitted preprocessing."""

    train: AutoencoderPartition
    validation: AutoencoderPartition
    preprocessor: AutoencoderPreprocessor
    test_customer_count: int


def build_autoencoder_partition(
    frame: pd.DataFrame,
    preprocessor: AutoencoderPreprocessor,
) -> AutoencoderPartition:
    """Convert historical customer features into aligned tensors."""

    validated = validate_autoencoder_frame(frame)

    values = preprocessor.transform(validated)

    features = torch.from_numpy(values)

    customer_ids = tuple(
        int(customer_id)
        for customer_id in validated["customer_id"]
    )

    if features.shape[0] != len(customer_ids):
        raise ValueError(
            "Autoencoder tensor and customer alignment mismatch"
        )

    if features.dtype != torch.float32:
        raise ValueError(
            "Autoencoder tensors must use float32"
        )

    if not torch.isfinite(features).all().item():
        raise ValueError(
            "Autoencoder tensor contains non-finite values"
        )

    return AutoencoderPartition(
        features=features,
        customer_ids=customer_ids,
    )


def prepare_autoencoder_partitions(
    raw: AutoencoderRawData,
) -> AutoencoderPreparedData:
    """Fit training preprocessing and transform both partitions."""

    if not isinstance(raw, AutoencoderRawData):
        raise TypeError(
            "Expected AutoencoderRawData"
        )

    if (
        isinstance(raw.test_customer_count, bool)
        or not isinstance(raw.test_customer_count, int)
        or raw.test_customer_count <= 0
    ):
        raise ValueError(
            "Invalid reserved test customer count"
        )

    train = validate_autoencoder_frame(raw.train)

    validation = validate_autoencoder_frame(
        raw.validation
    )

    train_ids = set(train["customer_id"])

    validation_ids = set(
        validation["customer_id"]
    )

    if train_ids.intersection(validation_ids):
        raise ValueError(
            "Customer leakage between autoencoder partitions"
        )

    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train)

    train_partition = build_autoencoder_partition(
        train,
        preprocessor,
    )

    validation_partition = build_autoencoder_partition(
        validation,
        preprocessor,
    )

    return AutoencoderPreparedData(
        train=train_partition,
        validation=validation_partition,
        preprocessor=preprocessor,
        test_customer_count=raw.test_customer_count,
    )


def load_autoencoder_prepared_data() -> AutoencoderPreparedData:
    """Load and preprocess historical customer partitions."""

    raw = load_autoencoder_raw_data()

    return prepare_autoencoder_partitions(raw)