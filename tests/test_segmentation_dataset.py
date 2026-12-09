"""Unit tests for historical customer segmentation datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.dataset import get_predictor_columns
from src.segmentation import dataset as segmentation
from src.segmentation.dataset import (
    get_segmentation_columns,
    get_segmentation_inputs,
    load_segmentation_dataset,
    validate_segmentation_dataset,
)
from src.utils.config import load_config


@pytest.fixture
def customer_data() -> pd.DataFrame:
    """Create reproducible historical customer features."""

    rng = np.random.default_rng(42)

    columns = get_predictor_columns()

    frame = pd.DataFrame(
        rng.uniform(
            1,
            100,
            size=(30, len(columns)),
        ),
        columns=columns,
    )

    frame["customer_id"] = range(1000, 1030)

    frame["prediction_date"] = pd.Timestamp(
        "2011-09-01"
    )

    return frame


def test_segmentation_columns() -> None:
    """Verify configured clustering feature selection."""

    columns = get_segmentation_columns()

    assert len(columns) == 8

    assert len(columns) == len(set(columns))

    assert set(columns).issubset(
        get_predictor_columns()
    )

    assert "customer_id" not in columns

    assert "prediction_date" not in columns


@pytest.mark.parametrize(
    "columns",
    [
        [],
        "frequency",
        [123],
        ["frequency", "frequency"],
        ["future_clv"],
        ["customer_id"],
    ],
)
def test_invalid_configuration(
    columns: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject invalid clustering feature configurations."""

    config = load_config()

    config["segmentation"]["features"] = columns

    monkeypatch.setattr(
        segmentation,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        get_segmentation_columns()


def test_valid_dataset(
    customer_data: pd.DataFrame,
) -> None:
    """Accept complete historical customer data."""

    validate_segmentation_dataset(customer_data)


def test_empty_dataset() -> None:
    """Reject an empty customer dataset."""

    with pytest.raises(
        ValueError,
        match="dataset is empty",
    ):
        validate_segmentation_dataset(pd.DataFrame())


def test_missing_feature(
    customer_data: pd.DataFrame,
) -> None:
    """Reject missing historical predictors."""

    frame = customer_data.drop(
        columns=["frequency"]
    )

    with pytest.raises(
        ValueError,
        match="Missing segmentation columns",
    ):
        validate_segmentation_dataset(frame)


def test_duplicate_columns(
    customer_data: pd.DataFrame,
) -> None:
    """Reject duplicate feature column names."""

    frame = pd.concat(
        [
            customer_data,
            customer_data[["frequency"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate dataset columns",
    ):
        validate_segmentation_dataset(frame)


def test_duplicate_customer(
    customer_data: pd.DataFrame,
) -> None:
    """Reject repeated customer identifiers."""

    frame = pd.concat(
        [
            customer_data,
            customer_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate customer identifiers",
    ):
        validate_segmentation_dataset(frame)


def test_missing_identifier(
    customer_data: pd.DataFrame,
) -> None:
    """Reject missing customer identifiers."""

    customer_data["customer_id"] = (
        customer_data["customer_id"].astype(float)
    )

    customer_data.loc[0, "customer_id"] = np.nan

    with pytest.raises(
        ValueError,
        match="Missing customer identifiers",
    ):
        validate_segmentation_dataset(customer_data)


def test_multiple_prediction_dates(
    customer_data: pd.DataFrame,
) -> None:
    """Reject mixed customer observation dates."""

    customer_data.loc[0, "prediction_date"] = (
        pd.Timestamp("2011-08-01")
    )

    with pytest.raises(
        ValueError,
        match="single prediction date",
    ):
        validate_segmentation_dataset(customer_data)


def test_invalid_prediction_date(
    customer_data: pd.DataFrame,
) -> None:
    """Reject invalid prediction date strings."""

    customer_data["prediction_date"] = (
        customer_data["prediction_date"].astype(str)
    )

    customer_data.loc[0, "prediction_date"] = (
        "invalid-date"
    )

    with pytest.raises(ValueError):
        validate_segmentation_dataset(customer_data)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_values(
    customer_data: pd.DataFrame,
    value: float,
) -> None:
    """Reject missing and infinite numerical features."""

    customer_data.loc[0, "monetary_total"] = value

    with pytest.raises(
        ValueError,
        match="non-finite values",
    ):
        validate_segmentation_dataset(customer_data)


@pytest.mark.parametrize(
    "column",
    [
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    ],
)
def test_target_leakage(
    customer_data: pd.DataFrame,
    column: str,
) -> None:
    """Reject every known future target column."""

    customer_data[column] = 1

    with pytest.raises(
        ValueError,
        match="Target leakage detected",
    ):
        validate_segmentation_dataset(customer_data)


def test_negative_historical_values(
    customer_data: pd.DataFrame,
) -> None:
    """Preserve legitimate negative historical values."""

    customer_data.loc[0, "historical_clv"] = -100.0

    customer_data.loc[
        0,
        "purchase_frequency_trend",
    ] = -0.5

    validate_segmentation_dataset(customer_data)

    X = get_segmentation_inputs(customer_data)

    assert X.loc[
        0,
        "purchase_frequency_trend",
    ] == -0.5


def test_segmentation_inputs(
    customer_data: pd.DataFrame,
) -> None:
    """Verify numerical clustering input extraction."""

    X = get_segmentation_inputs(customer_data)

    assert X.shape == (30, 8)

    assert list(X.columns) == get_segmentation_columns()

    assert np.isfinite(X.to_numpy()).all()

    assert all(
        dtype == np.dtype("float64")
        for dtype in X.dtypes
    )


def test_input_not_modified(
    customer_data: pd.DataFrame,
) -> None:
    """Ensure extraction does not mutate source data."""

    original = customer_data.copy(deep=True)

    X = get_segmentation_inputs(customer_data)

    X.loc[0, "frequency"] = 999.0

    pd.testing.assert_frame_equal(
        customer_data,
        original,
    )


def test_load_dataset(
    customer_data: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Load historical features without target files."""

    config = load_config()

    filename = config["features"]["output"][
        "advanced_customer_features"
    ]

    customer_data.iloc[::-1].to_csv(
        tmp_path / filename,
        index=False,
    )

    monkeypatch.setattr(
        segmentation,
        "get_project_path",
        lambda _: tmp_path,
    )

    result = load_segmentation_dataset()

    assert result.shape == (30, 22)

    assert result["customer_id"].is_monotonic_increasing

    assert pd.api.types.is_datetime64_any_dtype(
        result["prediction_date"]
    )

    assert not (
        tmp_path / "customer_targets.csv"
    ).exists()


def test_missing_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject a missing historical feature file."""

    monkeypatch.setattr(
        segmentation,
        "get_project_path",
        lambda _: tmp_path,
    )

    with pytest.raises(
        FileNotFoundError,
        match="Segmentation dataset missing",
    ):
        load_segmentation_dataset()