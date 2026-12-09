"""Unit tests for customer segmentation preprocessing."""

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.segmentation.dataset import (
    get_segmentation_columns,
)
from src.segmentation.preprocessing import (
    SegmentationLogTransformer,
    build_segmentation_preprocessor,
)
from src.utils.config import load_config


@pytest.fixture
def customer_inputs() -> pd.DataFrame:
    """Create representative numerical customer features."""

    return pd.DataFrame(
        {
            "recency_days": [
                10, 30, 90, 180, 300,
            ],
            "frequency": [
                20, 10, 5, 2, 1,
            ],
            "monetary_total": [
                100000, 5000, 1000, 500, 100,
            ],
            "average_basket_size": [
                1000, 500, 200, 100, 20,
            ],
            "purchase_frequency_trend": [
                0.5, 0.1, 0.0, -0.1, -0.5,
            ],
            "purchase_gap_variance": [
                100, 50, 20, 0, 0,
            ],
            "return_rate": [
                0.0, 0.01, 0.05, 0.1, 0.2,
            ],
            "discount_sensitivity": [
                0.0, 0.1, 0.2, 0.3, 0.4,
            ],
        }
    ).astype(float)


@pytest.fixture
def transformer() -> SegmentationLogTransformer:
    """Create the configured logarithmic transformer."""

    config = load_config()

    return SegmentationLogTransformer(
        feature_columns=get_segmentation_columns(),
        log_columns=config["segmentation"][
            "log_transform"
        ],
    )


def test_log_transformation(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Verify logarithmic transformations."""

    result = transformer.fit_transform(
        customer_inputs
    )

    for column in transformer.log_columns:
        np.testing.assert_allclose(
            result[column],
            np.log1p(customer_inputs[column]),
        )


def test_non_log_columns_preserved(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Preserve features not selected for Log1p."""

    result = transformer.fit_transform(
        customer_inputs
    )

    for column in customer_inputs.columns:
        if column not in transformer.log_columns:
            pd.testing.assert_series_equal(
                result[column],
                customer_inputs[column],
            )


def test_negative_trend_preserved(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Allow legitimate negative purchase trends."""

    result = transformer.fit_transform(
        customer_inputs
    )

    assert result.loc[
        4,
        "purchase_frequency_trend",
    ] == -0.5


def test_zero_values(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Verify zero remains zero after Log1p."""

    result = transformer.fit_transform(
        customer_inputs
    )

    assert result.loc[0, "return_rate"] == 0.0

    assert result.loc[
        3,
        "purchase_gap_variance",
    ] == 0.0


def test_negative_log_value(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject negative values in logarithmic columns."""

    customer_inputs.loc[0, "frequency"] = -1.0

    with pytest.raises(
        ValueError,
        match="Negative values in log column",
    ):
        transformer.fit(customer_inputs)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_input(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
    value: float,
) -> None:
    """Reject missing and infinite numerical values."""

    customer_inputs.loc[0, "monetary_total"] = value

    with pytest.raises(
        ValueError,
        match="non-finite values",
    ):
        transformer.fit(customer_inputs)


def test_empty_input(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject empty input data."""

    with pytest.raises(
        ValueError,
        match="input is empty",
    ):
        transformer.fit(
            customer_inputs.iloc[:0]
        )


def test_invalid_input_type(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject input without a DataFrame schema."""

    with pytest.raises(
        TypeError,
        match="Expected a pandas DataFrame",
    ):
        transformer.fit(
            customer_inputs.to_numpy()
        )


def test_missing_columns(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject missing feature columns."""

    frame = customer_inputs.drop(
        columns=["frequency"]
    )

    with pytest.raises(
        ValueError,
        match="columns do not match",
    ):
        transformer.fit(frame)


def test_changed_column_order(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject changed feature order."""

    frame = customer_inputs[
        list(reversed(customer_inputs.columns))
    ]

    with pytest.raises(
        ValueError,
        match="columns do not match",
    ):
        transformer.fit(frame)


def test_duplicate_input_columns(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject duplicate input columns."""

    frame = pd.concat(
        [
            customer_inputs,
            customer_inputs[["frequency"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate input columns",
    ):
        transformer.fit(frame)


def test_non_numeric_input(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Reject non-numerical customer feature values."""

    customer_inputs["frequency"] = (
        customer_inputs["frequency"].astype(object)
    )

    customer_inputs.loc[0, "frequency"] = "invalid"

    with pytest.raises(ValueError):
        transformer.fit(customer_inputs)


@pytest.mark.parametrize(
    "features, log_columns",
    [
        ("frequency", []),
        ([], []),
        ([123], []),
        (["frequency", "frequency"], []),
        (["frequency"], "frequency"),
        (["frequency"], [123]),
        (
            ["frequency"],
            ["frequency", "frequency"],
        ),
        (["frequency"], ["future_clv"]),
    ],
)
def test_invalid_configuration(
    customer_inputs: pd.DataFrame,
    features: Any,
    log_columns: Any,
) -> None:
    """Reject invalid transformation configurations."""

    transformer = SegmentationLogTransformer(
        feature_columns=features,
        log_columns=log_columns,
    )

    with pytest.raises(ValueError):
        transformer.fit(customer_inputs)


def test_transform_before_fit(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Require fitting before transformation."""

    with pytest.raises(NotFittedError):
        transformer.transform(customer_inputs)


def test_feature_names(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Preserve fitted feature names."""

    transformer.fit(customer_inputs)

    assert list(
        transformer.get_feature_names_out()
    ) == list(customer_inputs.columns)

    assert list(
        transformer.get_feature_names_out(
            customer_inputs.columns
        )
    ) == list(customer_inputs.columns)

    with pytest.raises(
        ValueError,
        match="feature names do not match",
    ):
        transformer.get_feature_names_out(
            ["invalid"]
        )


def test_input_not_modified(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Ensure preprocessing does not mutate source data."""

    original = customer_inputs.copy(deep=True)

    transformer.fit_transform(
        customer_inputs
    )

    pd.testing.assert_frame_equal(
        customer_inputs,
        original,
    )


def test_transformer_clone(
    customer_inputs: pd.DataFrame,
    transformer: SegmentationLogTransformer,
) -> None:
    """Verify compatibility with sklearn cloning."""

    copied = clone(transformer)

    result = copied.fit_transform(
        customer_inputs
    )

    assert result.shape == customer_inputs.shape


def test_pipeline_scaling(
    customer_inputs: pd.DataFrame,
) -> None:
    """Verify standardization of numerical features."""

    pipeline = build_segmentation_preprocessor()

    result = pipeline.fit_transform(
        customer_inputs
    )

    assert result.shape == (5, 8)

    assert np.isfinite(result).all()

    np.testing.assert_allclose(
        result.mean(axis=0),
        np.zeros(8),
        atol=1e-10,
    )

    np.testing.assert_allclose(
        result.std(axis=0),
        np.ones(8),
        atol=1e-10,
    )


def test_constant_feature(
    customer_inputs: pd.DataFrame,
) -> None:
    """Handle constant features without division errors."""

    customer_inputs["return_rate"] = 0.0

    pipeline = build_segmentation_preprocessor()

    result = pipeline.fit_transform(
        customer_inputs
    )

    index = customer_inputs.columns.get_loc(
        "return_rate"
    )

    np.testing.assert_allclose(
        result[:, index],
        np.zeros(len(customer_inputs)),
    )

    assert np.isfinite(result).all()


def test_transform_without_refitting(
    customer_inputs: pd.DataFrame,
) -> None:
    """Reuse fitted scaling statistics for new customers."""

    pipeline = build_segmentation_preprocessor()

    pipeline.fit(
        customer_inputs.iloc[:4]
    )

    scaler = pipeline.named_steps["scaler"]

    original_mean = scaler.mean_.copy()

    original_scale = scaler.scale_.copy()

    result = pipeline.transform(
        customer_inputs.iloc[4:]
    )

    assert result.shape == (1, 8)

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean,
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        original_scale,
    )

    assert scaler.n_samples_seen_ == 4


def test_pipeline_feature_names(
    customer_inputs: pd.DataFrame,
) -> None:
    """Verify feature names survive the complete pipeline."""

    pipeline = build_segmentation_preprocessor()

    pipeline.fit(customer_inputs)

    assert list(
        pipeline.get_feature_names_out()
    ) == list(customer_inputs.columns)


def test_pipeline_serialization(
    customer_inputs: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify fitted preprocessing can be saved and restored."""

    pipeline = build_segmentation_preprocessor()

    expected = pipeline.fit_transform(
        customer_inputs
    )

    path = tmp_path / "preprocessor.joblib"

    joblib.dump(pipeline, path)

    restored = joblib.load(path)

    actual = restored.transform(
        customer_inputs
    )

    np.testing.assert_allclose(
        actual,
        expected,
    )