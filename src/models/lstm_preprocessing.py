"""Training-only preprocessing for LSTM purchase sequences."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.features.product_categories import category_names
from src.features.purchase_sequences import NUMERIC_FEATURES
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


class LSTMPreprocessor:
    """Transform historical purchase events into numerical sequences."""

    def __init__(self) -> None:
        """Initialize preprocessing settings."""

        config = load_config()

        settings = config["modeling"]["lstm"]

        self.numeric_features = tuple(
            settings["numeric_features"]
        )

        if self.numeric_features != tuple(NUMERIC_FEATURES):
            raise ValueError(
                "Unexpected LSTM numerical features."
            )

        if settings["numeric_transform"] != "log1p_standardize":
            raise ValueError(
                "Unsupported numerical transformation."
            )

        self.categories = tuple(
            category_names(
                config["features"]["categories"]
            )
        )

        if (
            not self.categories
            or len(set(self.categories)) != len(self.categories)
        ):
            raise ValueError(
                "Invalid category configuration."
            )

        self.max_sequence_length = settings[
            "max_sequence_length"
        ]

        self.scaler = StandardScaler()

    @property
    def input_dim(self) -> int:
        """Return the number of features per purchase event."""

        return (
            len(self.numeric_features)
            + len(self.categories)
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return the ordered output feature names."""

        return (
            *self.numeric_features,
            *(
                f"category_{category}"
                for category in self.categories
            ),
        )

    def validate_sequence(
        self,
        sequence: pd.DataFrame,
    ) -> None:
        """Validate a single retained purchase sequence."""

        if not isinstance(sequence, pd.DataFrame):
            raise TypeError(
                "Sequence must be a pandas DataFrame."
            )

        if sequence.empty:
            raise ValueError(
                "Purchase sequence cannot be empty."
            )

        if len(sequence) > self.max_sequence_length:
            raise ValueError(
                "Purchase sequence exceeds maximum length."
            )

        required = [
            *self.numeric_features,
            "category",
        ]

        missing = set(required) - set(sequence.columns)

        if missing:
            raise ValueError(
                f"Missing sequence features: {sorted(missing)}"
            )

        if sequence[required].isna().any().any():
            raise ValueError(
                "Sequence contains missing values."
            )

        numeric = sequence[
            list(self.numeric_features)
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(numeric).all():
            raise ValueError(
                "Numerical sequence features must be finite."
            )

        if not sequence["purchase_amount"].gt(0).all():
            raise ValueError(
                "Purchase amounts must be positive."
            )

        if not sequence["purchase_gap_days"].ge(0).all():
            raise ValueError(
                "Purchase gaps cannot be negative."
            )

        if not sequence["days_before_cutoff"].gt(0).all():
            raise ValueError(
                "Cutoff distances must be positive."
            )

        if not sequence["category"].isin(
            self.categories
        ).all():
            raise ValueError(
                "Unknown purchase category."
            )

    def extract_numeric(
        self,
        sequence: pd.DataFrame,
    ) -> np.ndarray:
        """Extract and log-transform numerical features."""

        self.validate_sequence(sequence)

        values = sequence[
            list(self.numeric_features)
        ].to_numpy(dtype=np.float64)

        return np.log1p(values)

    def encode_categories(
        self,
        sequence: pd.DataFrame,
    ) -> np.ndarray:
        """Encode categories using the configured fixed vocabulary."""

        self.validate_sequence(sequence)

        mapping = {
            category: index
            for index, category in enumerate(
                self.categories
            )
        }

        indices = (
            sequence["category"]
            .map(mapping)
            .to_numpy(dtype=np.int64)
        )

        encoded = np.zeros(
            (len(sequence), len(self.categories)),
            dtype=np.float32,
        )

        encoded[
            np.arange(len(sequence)),
            indices,
        ] = 1.0

        return encoded

    def validate_collection(
        self,
        sequences: dict[int, pd.DataFrame],
    ) -> None:
        """Validate a collection of customer sequences."""

        if not isinstance(sequences, dict):
            raise TypeError(
                "Sequences must be provided as a dictionary."
            )

        if not sequences:
            raise ValueError(
                "Customer sequences cannot be empty."
            )

        for customer_id, sequence in sequences.items():

            if (
                isinstance(customer_id, bool)
                or not isinstance(
                    customer_id,
                    (int, np.integer),
                )
            ):
                raise ValueError(
                    "Customer identifiers must be integers."
                )

            self.validate_sequence(sequence)

            if "customer_id" in sequence.columns:

                if not sequence["customer_id"].eq(
                    customer_id
                ).all():
                    raise ValueError(
                        "Sequence customer identifier mismatch."
                    )

    def fit(
        self,
        sequences: dict[int, pd.DataFrame],
    ) -> "LSTMPreprocessor":
        """Fit numerical scaling using training events only."""

        self.validate_collection(sequences)

        numeric = np.concatenate(
            [
                self.extract_numeric(sequence)
                for sequence in sequences.values()
            ],
            axis=0,
        )

        scaler = StandardScaler()

        scaler.fit(numeric)

        self.scaler = scaler

        self.training_customers_ = len(sequences)

        self.training_events_ = len(numeric)

        logger.info(
            "LSTM preprocessor fitted | customers=%d | "
            "events=%d | input_dim=%d",
            self.training_customers_,
            self.training_events_,
            self.input_dim,
        )

        return self

    def transform_sequence(
        self,
        sequence: pd.DataFrame,
    ) -> np.ndarray:
        """Transform one sequence without changing fitted statistics."""

        check_is_fitted(self.scaler)

        numeric = self.extract_numeric(sequence)

        scaled = self.scaler.transform(numeric)

        categories = self.encode_categories(sequence)

        transformed = np.concatenate(
            [scaled, categories],
            axis=1,
        ).astype(np.float32)

        if transformed.shape != (
            len(sequence),
            self.input_dim,
        ):
            raise RuntimeError(
                "Unexpected transformed sequence dimensions."
            )

        if not np.isfinite(transformed).all():
            raise ValueError(
                "Transformed sequence contains nonfinite values."
            )

        return np.ascontiguousarray(transformed)

    def transform(
        self,
        sequences: dict[int, pd.DataFrame],
    ) -> dict[int, np.ndarray]:
        """Transform customer sequences using fitted statistics."""

        check_is_fitted(self.scaler)

        self.validate_collection(sequences)

        return {
            customer_id: self.transform_sequence(sequence)
            for customer_id, sequence in sequences.items()
        }

    def fit_transform(
        self,
        sequences: dict[int, pd.DataFrame],
    ) -> dict[int, np.ndarray]:
        """Fit and transform the supplied training sequences."""

        return self.fit(sequences).transform(sequences)