"""Tests for supervised dataset preparation."""

import numpy as np
import pandas as pd
import pytest

from src.models.dataset import (
    get_churn_inputs,
    get_predictor_columns,
    merge_model_dataset,
)


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a small supervised dataset."""
    features = pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104],
            "prediction_date": ["2011-09-01"] * 4,
        }
    )

    for column in get_predictor_columns():
        features[column] = [1.0, 2.0, 3.0, 4.0]

    targets = pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104],
            "prediction_date": ["2011-09-01"] * 4,
            "churn_label": [0, 1, 0, 1],
            "future_clv": [100.0, 0.0, 200.0, 0.0],
            "next_purchase_days": [10.0, np.nan, 20.0, np.nan],
            "next_purchase_category": [
                "home_decor", None, "seasonal", None
            ],
        }
    )

    return features, targets


def test_successful_merge(sample_data):
    features, targets = sample_data

    dataset = merge_model_dataset(features, targets)

    assert dataset.shape == (4, 26)


def test_predictor_count(sample_data):
    features, targets = sample_data

    dataset = merge_model_dataset(features, targets)
    X, y = get_churn_inputs(dataset)

    assert X.shape == (4, 20)
    assert y.shape == (4,)


def test_identifiers_excluded(sample_data):
    features, targets = sample_data

    dataset = merge_model_dataset(features, targets)
    X, _ = get_churn_inputs(dataset)

    assert "customer_id" not in X.columns
    assert "prediction_date" not in X.columns


def test_targets_excluded(sample_data):
    features, targets = sample_data

    dataset = merge_model_dataset(features, targets)
    X, _ = get_churn_inputs(dataset)

    assert "churn_label" not in X.columns
    assert "future_clv" not in X.columns
    assert "next_purchase_days" not in X.columns
    assert "next_purchase_category" not in X.columns


def test_duplicate_customer(sample_data):
    features, targets = sample_data

    features = pd.concat([features, features.iloc[[0]]])

    with pytest.raises(ValueError, match="duplicate"):
        merge_model_dataset(features, targets)


def test_missing_predictor(sample_data):
    features, targets = sample_data

    features = features.drop(columns=["recency_days"])

    with pytest.raises(ValueError, match="Missing feature"):
        merge_model_dataset(features, targets)


def test_invalid_churn_label(sample_data):
    features, targets = sample_data

    targets.loc[0, "churn_label"] = 5

    with pytest.raises(ValueError, match="binary"):
        merge_model_dataset(features, targets)


def test_mismatched_customers(sample_data):
    features, targets = sample_data

    targets.loc[0, "customer_id"] = 999

    with pytest.raises(ValueError, match="do not match"):
        merge_model_dataset(features, targets)


def test_missing_feature_value(sample_data):
    features, targets = sample_data

    features.loc[0, "monetary_total"] = np.nan

    with pytest.raises(ValueError, match="missing or infinite"):
        merge_model_dataset(features, targets)


def test_infinite_feature_value(sample_data):
    features, targets = sample_data

    features.loc[0, "monetary_total"] = np.inf

    with pytest.raises(ValueError, match="missing or infinite"):
        merge_model_dataset(features, targets)


def test_target_leakage(sample_data):
    features, targets = sample_data

    features["future_clv"] = targets["future_clv"]

    with pytest.raises(ValueError, match="Target leakage"):
        merge_model_dataset(features, targets)


def test_empty_dataset(sample_data):
    features, targets = sample_data

    with pytest.raises(ValueError, match="empty"):
        merge_model_dataset(features.iloc[:0], targets)


def test_single_churn_class(sample_data):
    features, targets = sample_data

    targets["churn_label"] = 1

    with pytest.raises(ValueError, match="Both churn classes"):
        merge_model_dataset(features, targets)