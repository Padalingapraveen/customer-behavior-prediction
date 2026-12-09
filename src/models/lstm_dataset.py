"""Leakage-safe dataset preparation for LSTM purchase timing."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.interim_loader import load_interim_dataset
from src.features.purchase_sequences import (
    build_customer_sequences,
    build_purchase_events,
)
from src.models.ann_dataset import load_ann_training_frames
from src.models.lstm_preprocessing import LSTMPreprocessor
from src.utils.config import load_config


class LSTMDataset(Dataset):
    """Store customer sequences and aligned regression targets."""

    def __init__(
        self,
        sequences: dict[int, np.ndarray],
        targets: pd.Series,
    ) -> None:
        """Initialize validated customer-level samples."""

        if not sequences or targets.empty:
            raise ValueError("Dataset cannot be empty.")

        if targets.index.has_duplicates:
            raise ValueError("Duplicate target customer IDs.")

        if targets.index.hasnans:
            raise ValueError("Missing target customer IDs.")

        if set(sequences) != set(targets.index):
            raise ValueError(
                "Sequence and target customer IDs do not match."
            )

        config = load_config()

        settings = config["modeling"]["lstm"]

        horizon = config["features"]["churn_window_days"]

        input_dim = LSTMPreprocessor().input_dim

        self.customer_ids = tuple(sorted(sequences))

        self.input_dim = input_dim

        self.sequences = []

        target_values = targets.loc[
            list(self.customer_ids)
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(target_values).all():
            raise ValueError("Targets must be finite.")

        if not (
            (target_values >= 0)
            & (target_values < horizon)
        ).all():
            raise ValueError(
                "Purchase timing targets exceed the valid horizon."
            )

        for customer_id in self.customer_ids:

            values = sequences[customer_id]

            if not isinstance(values, np.ndarray):
                raise TypeError(
                    "Sequences must be NumPy arrays."
                )

            if (
                values.ndim != 2
                or values.shape[1] != input_dim
            ):
                raise ValueError(
                    "Invalid sequence feature dimensions."
                )

            if not (
                1 <= len(values)
                <= settings["max_sequence_length"]
            ):
                raise ValueError(
                    "Invalid sequence length."
                )

            if values.dtype != np.float32:
                raise ValueError(
                    "Sequence data must use float32."
                )

            if not np.isfinite(values).all():
                raise ValueError(
                    "Sequence contains nonfinite values."
                )

            self.sequences.append(
                torch.from_numpy(
                    np.ascontiguousarray(values).copy()
                )
            )

        self.targets = torch.tensor(
            target_values,
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        """Return the number of customer samples."""

        return len(self.customer_ids)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return sequence, target and customer identifier."""

        return (
            self.sequences[index],
            self.targets[index],
            self.customer_ids[index],
        )


@dataclass
class LSTMRawData:
    """Store unscaled sequences and aligned timing targets."""

    train_sequences: dict[int, pd.DataFrame]
    validation_sequences: dict[int, pd.DataFrame]
    train_targets: pd.Series
    validation_targets: pd.Series


@dataclass
class LSTMPreparedData:
    """Store prepared datasets and fitted preprocessing."""

    train: LSTMDataset
    validation: LSTMDataset
    preprocessor: LSTMPreprocessor


def select_timing_customers(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Select customers with observed next purchase timing."""

    required = {
        "customer_id",
        "prediction_date",
        "churn_label",
        "next_purchase_days",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing timing columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Customer partition is empty.")

    if frame["customer_id"].isna().any():
        raise ValueError("Missing customer identifiers.")

    if frame["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer identifiers.")

    if not frame["churn_label"].isin([0, 1]).all():
        raise ValueError("Invalid churn labels.")

    observed = frame["next_purchase_days"].notna()

    if not observed.eq(frame["churn_label"].eq(0)).all():
        raise ValueError(
            "Purchase timing and churn targets are inconsistent."
        )

    selected = frame.loc[observed].copy()

    if selected.empty:
        raise ValueError(
            "No observed purchase timing targets."
        )

    config = load_config()

    cutoff = pd.Timestamp(
        config["features"]["prediction_date"]
    )

    dates = pd.to_datetime(
        frame["prediction_date"],
        errors="raise",
    )

    if not dates.eq(cutoff).all():
        raise ValueError(
            "Unexpected customer prediction dates."
        )

    horizon = config["features"]["churn_window_days"]

    values = selected[
        "next_purchase_days"
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Invalid purchase timing values.")

    if not (
        (values >= 0)
        & (values < horizon)
    ).all():
        raise ValueError(
            "Purchase timing outside observation window."
        )

    return (
        selected.sort_values("customer_id")
        .reset_index(drop=True)
    )


def extract_timing_targets(
    frame: pd.DataFrame,
) -> pd.Series:
    """Extract purchase timing targets indexed by customer ID."""

    selected = select_timing_customers(frame)

    return (
        selected.set_index("customer_id")[
            "next_purchase_days"
        ]
        .astype(np.float64)
        .copy()
    )


def load_lstm_raw_data() -> LSTMRawData:
    """Load historical sequences without fitting preprocessing."""

    config = load_config()

    cutoff = config["features"]["prediction_date"]

    train, validation = load_ann_training_frames()

    if not set(train["customer_id"]).isdisjoint(
        validation["customer_id"]
    ):
        raise ValueError(
            "Training and validation customers overlap."
        )

    train = select_timing_customers(train)

    validation = select_timing_customers(validation)

    transactions = load_interim_dataset(
        "customer_transactions"
    )

    eligible_ids = pd.concat(
        [
            train["customer_id"],
            validation["customer_id"],
        ],
        ignore_index=True,
    )

    selected = transactions.loc[
        transactions["customer_id"].isin(eligible_ids)
    ].copy()

    events = build_purchase_events(
        selected,
        cutoff,
    )

    train_sequences = build_customer_sequences(
        events,
        train["customer_id"],
        cutoff,
    )

    validation_sequences = build_customer_sequences(
        events,
        validation["customer_id"],
        cutoff,
    )

    return LSTMRawData(
        train_sequences=train_sequences,
        validation_sequences=validation_sequences,
        train_targets=extract_timing_targets(train),
        validation_targets=extract_timing_targets(
            validation
        ),
    )


def prepare_lstm_partitions(
    raw: LSTMRawData,
) -> LSTMPreparedData:
    """Fit preprocessing on training sequences exclusively."""

    if not set(raw.train_sequences).isdisjoint(
        raw.validation_sequences
    ):
        raise ValueError(
            "Training and validation sequences overlap."
        )

    if set(raw.train_sequences) != set(
        raw.train_targets.index
    ):
        raise ValueError(
            "Training sequence and target mismatch."
        )

    if set(raw.validation_sequences) != set(
        raw.validation_targets.index
    ):
        raise ValueError(
            "Validation sequence and target mismatch."
        )

    preprocessor = LSTMPreprocessor()

    train_encoded = preprocessor.fit_transform(
        raw.train_sequences
    )

    validation_encoded = preprocessor.transform(
        raw.validation_sequences
    )

    return LSTMPreparedData(
        train=LSTMDataset(
            train_encoded,
            raw.train_targets,
        ),
        validation=LSTMDataset(
            validation_encoded,
            raw.validation_targets,
        ),
        preprocessor=preprocessor,
    )


def load_lstm_data() -> LSTMPreparedData:
    """Load and prepare official LSTM development partitions."""

    return prepare_lstm_partitions(
        load_lstm_raw_data()
    )