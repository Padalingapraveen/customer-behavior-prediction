"""Create reproducible stratified customer dataset splits."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.dataset import KEY_COLUMNS
from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def split_dataset(
    dataset: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Create training, validation and testing partitions."""
    config = load_config()
    settings = config["modeling"]["split"]
    seed = config["project"]["random_seed"]

    train_size = settings["train_size"]
    validation_size = settings["validation_size"]
    test_size = settings["test_size"]

    ratios = [train_size, validation_size, test_size]

    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("Split ratios must be positive")

    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to one")

    if dataset["customer_id"].duplicated().any():
        raise ValueError("Dataset contains repeated customers")

    if not dataset["churn_label"].isin([0, 1]).all():
        raise ValueError("Invalid churn labels")

    if dataset["churn_label"].nunique() != 2:
        raise ValueError("Both churn classes are required")

    dataset = dataset.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    stratify = (
        dataset["churn_label"]
        if settings["stratify"]
        else None
    )

    train, remaining = train_test_split(
        dataset,
        train_size=train_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )

    remaining_stratify = (
        remaining["churn_label"]
        if settings["stratify"]
        else None
    )

    validation, test = train_test_split(
        remaining,
        test_size=test_size / (validation_size + test_size),
        random_state=seed,
        shuffle=True,
        stratify=remaining_stratify,
    )

    splits = {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }

    validate_splits(splits, dataset)

    for name, frame in splits.items():
        logger.info(
            "%s split: %d customers",
            name,
            len(frame),
        )

    return splits


def validate_splits(
    splits: dict[str, pd.DataFrame],
    original: pd.DataFrame,
) -> None:
    """Ensure all customers appear in exactly one partition."""
    required = {"train", "validation", "test"}

    if set(splits) != required:
        raise ValueError("Invalid split names")

    customer_sets = {}

    for name, frame in splits.items():
        if frame.empty:
            raise ValueError(f"{name} split is empty")

        if frame["customer_id"].duplicated().any():
            raise ValueError(f"Duplicate customers in {name}")

        if frame["churn_label"].nunique() != 2:
            raise ValueError(f"Missing churn class in {name}")

        customer_sets[name] = set(frame["customer_id"])

    train = customer_sets["train"]
    validation = customer_sets["validation"]
    test = customer_sets["test"]

    if train & validation or train & test or validation & test:
        raise ValueError("Customer leakage between partitions")

    if train | validation | test != set(original["customer_id"]):
        raise ValueError("Split customer coverage is incomplete")

    if sum(len(frame) for frame in splits.values()) != len(original):
        raise ValueError("Split row count mismatch")

    logger.info("Split validation passed")


def save_split_manifest(
    splits: dict[str, pd.DataFrame],
) -> Path:
    """Save customer partition assignments for reproducibility."""
    config = load_config()

    directory = get_project_path(
        config["paths"]["processed_data"]
    )

    directory.mkdir(parents=True, exist_ok=True)

    filename = config["modeling"]["output"]["split_manifest"]
    path = directory / filename

    manifest = pd.concat(
        [
            frame[KEY_COLUMNS].assign(split=name)
            for name, frame in splits.items()
        ],
        ignore_index=True,
    )

    manifest = manifest.sort_values(KEY_COLUMNS)

    manifest.to_csv(path, index=False)

    logger.info("Split manifest saved: %s", path)

    return path