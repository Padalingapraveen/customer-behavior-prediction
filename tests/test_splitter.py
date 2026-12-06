"""Tests for stratified customer splitting."""

import pandas as pd
import pytest

from src.models.splitter import split_dataset, validate_splits


@pytest.fixture
def sample_dataset() -> pd.DataFrame:
    """Create a moderately imbalanced customer dataset."""
    return pd.DataFrame(
        {
            "customer_id": range(1000),
            "prediction_date": pd.Timestamp("2011-09-01"),
            "churn_label": [1] * 570 + [0] * 430,
        }
    )


def test_split_sizes(sample_dataset):
    splits = split_dataset(sample_dataset)

    assert len(splits["train"]) == 700
    assert len(splits["validation"]) == 150
    assert len(splits["test"]) == 150


def test_total_customer_count(sample_dataset):
    splits = split_dataset(sample_dataset)

    assert sum(len(frame) for frame in splits.values()) == 1000


def test_no_customer_overlap(sample_dataset):
    splits = split_dataset(sample_dataset)

    train = set(splits["train"]["customer_id"])
    validation = set(splits["validation"]["customer_id"])
    test = set(splits["test"]["customer_id"])

    assert not train.intersection(validation)
    assert not train.intersection(test)
    assert not validation.intersection(test)


def test_stratification(sample_dataset):
    splits = split_dataset(sample_dataset)

    original_ratio = sample_dataset["churn_label"].mean()

    for frame in splits.values():
        assert abs(
            frame["churn_label"].mean() - original_ratio
        ) < 0.01


def test_reproducible_splits(sample_dataset):
    first = split_dataset(sample_dataset)
    second = split_dataset(sample_dataset)

    for name in first:
        pd.testing.assert_frame_equal(
            first[name],
            second[name],
        )


def test_input_order_invariance(sample_dataset):
    first = split_dataset(sample_dataset)

    shuffled = sample_dataset.sample(
        frac=1,
        random_state=99,
    )

    second = split_dataset(shuffled)

    for name in first:
        pd.testing.assert_frame_equal(
            first[name],
            second[name],
        )


def test_duplicate_customers(sample_dataset):
    duplicated = pd.concat(
        [sample_dataset, sample_dataset.iloc[[0]]]
    )

    with pytest.raises(ValueError, match="repeated customers"):
        split_dataset(duplicated)


def test_invalid_churn_labels(sample_dataset):
    sample_dataset.loc[0, "churn_label"] = 9

    with pytest.raises(ValueError, match="Invalid churn"):
        split_dataset(sample_dataset)


def test_single_class(sample_dataset):
    sample_dataset["churn_label"] = 1

    with pytest.raises(ValueError, match="Both churn classes"):
        split_dataset(sample_dataset)


def test_overlap_detection(sample_dataset):
    splits = split_dataset(sample_dataset)

    splits["test"] = splits["validation"].copy()

    with pytest.raises(ValueError, match="Customer leakage"):
        validate_splits(splits, sample_dataset)


def test_invalid_split_names(sample_dataset):
    splits = split_dataset(sample_dataset)

    del splits["test"]

    with pytest.raises(ValueError, match="Invalid split names"):
        validate_splits(splits, sample_dataset)


def test_empty_partition(sample_dataset):
    splits = split_dataset(sample_dataset)

    splits["test"] = splits["test"].iloc[:0]

    with pytest.raises(ValueError, match="empty"):
        validate_splits(splits, sample_dataset)