"""Tests for leakage-safe model preprocessing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.models.dataset import get_predictor_columns
from src.models.preprocessing import (
    EngagementTransformer,
    attach_customer_country,
    build_preprocessor,
    get_model_inputs,
)


@pytest.fixture
def sample_features() -> pd.DataFrame:
    """Create numerical and categorical customer features."""

    frame = pd.DataFrame()

    for column in get_predictor_columns():
        frame[column] = [1.0, 2.0, 3.0, 4.0]

    frame["recency_days"] = [40, 30, 20, 10]

    frame["frequency"] = [1, 2, 3, 4]

    frame["monetary_total"] = [
        100.0, 200.0, 300.0, 400.0
    ]

    frame["engagement_score"] = 0.0

    frame["country"] = [
        "United Kingdom",
        "France",
        "Germany",
        "United Kingdom",
    ]

    return frame


@pytest.fixture
def country_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create historical and future transaction records."""

    dataset = pd.DataFrame(
        {
            "customer_id": [101, 102],
            "prediction_date": pd.Timestamp("2011-09-01"),
        }
    )

    transactions = pd.DataFrame(
        {
            "customer_id": [101, 101, 101, 102, 102],
            "invoice": ["1", "2", "3", "4", "5"],
            "invoice_date": pd.to_datetime(
                [
                    "2011-07-01",
                    "2011-08-01",
                    "2011-09-01",
                    "2011-08-01",
                    "2011-08-15",
                ]
            ),
            "country": [
                "France",
                "Germany",
                "USA",
                "United Kingdom",
                "Spain",
            ],
            "transaction_type": [
                "purchase",
                "purchase",
                "purchase",
                "purchase",
                "return",
            ],
        }
    )

    return dataset, transactions


def test_country_extraction(country_data):
    dataset, transactions = country_data

    result = attach_customer_country(
        dataset,
        transactions,
    )

    assert result["country"].tolist() == [
        "Germany",
        "United Kingdom",
    ]


def test_future_country_excluded(country_data):
    dataset, transactions = country_data

    result = attach_customer_country(
        dataset,
        transactions,
    )

    assert "USA" not in result["country"].values


def test_return_country_excluded(country_data):
    dataset, transactions = country_data

    result = attach_customer_country(
        dataset,
        transactions,
    )

    assert "Spain" not in result["country"].values


def test_missing_country(country_data):
    dataset, transactions = country_data

    transactions = transactions.loc[
        transactions["customer_id"].eq(101)
    ]

    with pytest.raises(ValueError, match="Historical country missing"):
        attach_customer_country(dataset, transactions)


def test_engagement_score_range(sample_features):
    transformer = EngagementTransformer()

    result = transformer.fit_transform(sample_features)

    assert result["engagement_score"].between(
        0, 100
    ).all()


def test_engagement_ordering(sample_features):
    transformer = EngagementTransformer()

    result = transformer.fit_transform(sample_features)

    assert result["engagement_score"].is_monotonic_increasing


def test_training_reference_only(sample_features):
    train = sample_features.iloc[:3].copy()

    validation = sample_features.iloc[3:].copy()

    transformer = EngagementTransformer().fit(train)

    transformer.transform(validation)

    assert len(transformer.reference_) == 3


def test_validation_batch_invariance(sample_features):
    transformer = EngagementTransformer().fit(
        sample_features.iloc[:2]
    )

    first = sample_features.iloc[[2]].copy()

    batch = sample_features.iloc[2:].copy()

    result_one = transformer.transform(first)

    result_batch = transformer.transform(batch)

    assert np.isclose(
        result_one["engagement_score"].iloc[0],
        result_batch["engagement_score"].iloc[0],
    )


def test_original_features_unchanged(sample_features):
    original = sample_features.copy(deep=True)

    transformer = EngagementTransformer()

    transformer.fit_transform(sample_features)

    pd.testing.assert_frame_equal(
        original,
        sample_features,
    )


def test_transform_before_fit(sample_features):
    transformer = EngagementTransformer()

    with pytest.raises(NotFittedError):
        transformer.transform(sample_features)


def test_missing_rfm_column(sample_features):
    frame = sample_features.drop(columns="frequency")

    with pytest.raises(ValueError, match="Missing engagement"):
        EngagementTransformer().fit(frame)


def test_invalid_rfm_values(sample_features):
    sample_features.loc[0, "monetary_total"] = np.inf

    with pytest.raises(ValueError, match="Invalid RFM"):
        EngagementTransformer().fit(sample_features)


def test_numeric_scaling(sample_features):
    preprocessor = build_preprocessor(
        scale_numeric=True
    )

    result = preprocessor.fit_transform(
        sample_features
    )

    assert np.allclose(
        result[:, :20].mean(axis=0),
        0,
        atol=1e-8,
    )


def test_tree_numeric_not_scaled(sample_features):
    preprocessor = build_preprocessor(
        scale_numeric=False
    )

    result = preprocessor.fit_transform(
        sample_features
    )

    assert np.allclose(
        result[:, 0],
        sample_features["recency_days"],
    )


def test_unknown_country(sample_features):
    preprocessor = build_preprocessor()

    preprocessor.fit(sample_features)

    unknown = sample_features.iloc[[0]].copy()

    unknown["country"] = "Unseen Country"

    result = preprocessor.transform(unknown)

    assert np.isfinite(result).all()

    assert np.allclose(
        result[:, 20:],
        0,
    )


def test_consistent_output_shape(sample_features):
    train = sample_features.iloc[:3]

    validation = sample_features.iloc[3:]

    preprocessor = build_preprocessor()

    train_result = preprocessor.fit_transform(train)

    val_result = preprocessor.transform(validation)

    assert train_result.shape[1] == val_result.shape[1]


def test_pipeline_clone(sample_features):
    preprocessor = build_preprocessor()

    copied = clone(preprocessor)

    result = copied.fit_transform(sample_features)

    assert result.shape[0] == len(sample_features)


def test_model_inputs(sample_features):
    sample_features["customer_id"] = [1, 2, 3, 4]

    sample_features["prediction_date"] = "2011-09-01"

    sample_features["churn_label"] = [0, 1, 0, 1]

    sample_features["future_clv"] = [100, 0, 200, 0]

    X, y = get_model_inputs(sample_features)

    assert X.shape == (4, 21)

    assert y.tolist() == [0, 1, 0, 1]

    assert "customer_id" not in X.columns

    assert "future_clv" not in X.columns

    assert "prediction_date" not in X.columns


def test_feature_names(sample_features):
    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(
        sample_features
    )

    names = preprocessor.get_feature_names_out()

    assert len(names) == transformed.shape[1]

    assert "numeric__engagement_score" in names

    assert "country__country_France" in names


def test_validation_does_not_change_reference(sample_features):
    train = sample_features.iloc[:3]

    validation = sample_features.iloc[3:]

    preprocessor = build_preprocessor().fit(train)

    transformer = preprocessor.named_steps["engagement"]

    original = transformer.reference_.copy(deep=True)

    preprocessor.transform(validation)

    pd.testing.assert_frame_equal(
        original,
        transformer.reference_,
    )