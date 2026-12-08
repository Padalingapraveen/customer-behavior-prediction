"""Tests for leakage-safe regression dataset preparation."""

import numpy as np
import pandas as pd
import pytest

from src.models.dataset import get_predictor_columns
from src.models.regression_dataset import (
    get_regression_inputs,
)


@pytest.fixture
def dataset() -> pd.DataFrame:
    """Create synthetic customer regression records."""

    rng = np.random.default_rng(42)

    columns = get_predictor_columns()

    frame = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(100, len(columns)),
        ),
        columns=columns,
    )

    frame["customer_id"] = range(1000, 1100)

    frame["prediction_date"] = pd.Timestamp(
        "2011-09-01"
    )

    frame["country"] = "United Kingdom"

    frame["churn_label"] = 0

    frame["future_clv"] = rng.uniform(
        -100,
        1000,
        size=100,
    )

    frame["next_purchase_days"] = 10

    frame["next_purchase_category"] = "home_decor"

    return frame


def test_valid_inputs(
    dataset: pd.DataFrame,
) -> None:
    """Verify regression input and target shapes."""

    X, y = get_regression_inputs(dataset)

    assert X.shape == (
        len(dataset),
        len(get_predictor_columns()) + 1,
    )

    assert y.shape == (len(dataset),)


def test_target_leakage(
    dataset: pd.DataFrame,
) -> None:
    """Ensure identifiers and future targets are excluded."""

    X, _ = get_regression_inputs(dataset)

    excluded = {
        "customer_id",
        "prediction_date",
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    }

    assert excluded.isdisjoint(X.columns)


def test_negative_targets(
    dataset: pd.DataFrame,
) -> None:
    """Preserve negative and zero future net spending."""

    dataset.loc[0, "future_clv"] = -100.0

    dataset.loc[1, "future_clv"] = 0.0

    _, y = get_regression_inputs(dataset)

    assert y.iloc[0] == -100.0

    assert y.iloc[1] == 0.0


def test_empty_dataset() -> None:
    """Reject an empty dataset."""

    with pytest.raises(
        ValueError,
        match="Regression dataset is empty",
    ):
        get_regression_inputs(pd.DataFrame())


def test_missing_target(
    dataset: pd.DataFrame,
) -> None:
    """Reject a missing regression target."""

    dataset = dataset.drop(columns=["future_clv"])

    with pytest.raises(
        ValueError,
        match="Missing regression columns",
    ):
        get_regression_inputs(dataset)


def test_missing_predictor(
    dataset: pd.DataFrame,
) -> None:
    """Reject a missing predictor column."""

    dataset = dataset.drop(columns=["recency_days"])

    with pytest.raises(
        ValueError,
        match="Missing regression columns",
    ):
        get_regression_inputs(dataset)


def test_null_predictor(
    dataset: pd.DataFrame,
) -> None:
    """Reject missing predictor values."""

    dataset.loc[0, "recency_days"] = np.nan

    with pytest.raises(
        ValueError,
        match="predictors contain missing",
    ):
        get_regression_inputs(dataset)


def test_infinite_predictor(
    dataset: pd.DataFrame,
) -> None:
    """Reject infinite numerical predictors."""

    dataset.loc[0, "recency_days"] = np.inf

    with pytest.raises(
        ValueError,
        match="predictors contain non-finite",
    ):
        get_regression_inputs(dataset)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_target(
    dataset: pd.DataFrame,
    value: float,
) -> None:
    """Reject non-finite regression targets."""

    dataset.loc[0, "future_clv"] = value

    with pytest.raises(
        ValueError,
        match="targets contain non-finite",
    ):
        get_regression_inputs(dataset)


def test_input_not_modified(
    dataset: pd.DataFrame,
) -> None:
    """Ensure input extraction does not mutate the dataset."""

    original = dataset.copy(deep=True)

    X, y = get_regression_inputs(dataset)

    X.iloc[0, 0] = -999

    y.iloc[0] = -999

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )