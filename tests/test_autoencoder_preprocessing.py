"""Tests for leakage-safe autoencoder preprocessing."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.exceptions import NotFittedError

from src.models import autoencoder_preprocessing as module
from src.models.autoencoder_dataset import AutoencoderRawData
from src.models.autoencoder_preprocessing import (
    AutoencoderPartition,
    AutoencoderPreparedData,
    AutoencoderPreprocessor,
    build_autoencoder_partition,
    load_autoencoder_prepared_data,
    prepare_autoencoder_partitions,
)
from src.utils.config import load_config


@pytest.fixture
def train_frame() -> pd.DataFrame:
    """Create synthetic historical training customers."""

    return pd.DataFrame(
        {
            "customer_id": [1001, 1002, 1003, 1004],
            "prediction_date": ["2011-09-01"] * 4,
            "monetary_total": [
                100.0, 200.0, 500.0, 1000.0
            ],
            "monetary_average": [
                50.0, 100.0, 125.0, 200.0
            ],
            "frequency": [2, 2, 4, 5],
            "average_basket_size": [
                10.0, 20.0, 30.0, 40.0
            ],
            "return_rate": [
                0.0, 0.1, 0.2, 0.3
            ],
            "purchase_frequency_trend": [
                -0.5, 0.0, 0.5, 1.0
            ],
            "purchase_gap_variance": [
                0.0, 10.0, 50.0, 100.0
            ],
            "discount_sensitivity": [
                0.0, 0.1, 0.2, 0.3
            ],
        }
    )


@pytest.fixture
def validation_frame(train_frame) -> pd.DataFrame:
    """Create independent validation customers."""

    frame = train_frame.iloc[:2].copy()

    frame["customer_id"] = [2001, 2002]

    frame["monetary_total"] = [
        10000.0, 20000.0
    ]

    return frame.reset_index(drop=True)


@pytest.fixture
def raw_data(
    train_frame,
    validation_frame,
) -> AutoencoderRawData:
    """Create independent historical partitions."""

    return AutoencoderRawData(
        train=train_frame,
        validation=validation_frame,
        test_customer_count=2,
    )


def test_initialization():
    preprocessor = AutoencoderPreprocessor()

    assert preprocessor.input_dim == 8

    assert len(preprocessor.feature_names) == 8

    assert len(preprocessor.log_features) == 6


def test_invalid_scaling(monkeypatch):
    config = deepcopy(load_config())

    config["modeling"]["autoencoder"][
        "scaling"
    ] = "unsupported"

    monkeypatch.setattr(
        module,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        AutoencoderPreprocessor()


def test_unfitted_transform(train_frame):
    preprocessor = AutoencoderPreprocessor()

    with pytest.raises(NotFittedError):
        preprocessor.transform(train_frame)


def test_fit_returns_self(train_frame):
    preprocessor = AutoencoderPreprocessor()

    assert preprocessor.fit(train_frame) is preprocessor


def test_training_customer_count(train_frame):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    assert preprocessor.training_customers_ == 4


def test_fitted_feature_names(train_frame):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    assert (
        preprocessor.feature_names_
        == preprocessor.feature_names
    )


def test_fit_transform_shape(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    assert values.shape == (4, 8)


def test_output_dtype(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    assert values.dtype == np.float32


def test_contiguous_output(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    assert values.flags.c_contiguous


def test_finite_output(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    assert np.isfinite(values).all()


def test_training_zero_mean(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    np.testing.assert_allclose(
        values.mean(axis=0),
        np.zeros(8),
        atol=1e-6,
    )


def test_training_unit_variance(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    np.testing.assert_allclose(
        values.var(axis=0),
        np.ones(8),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "feature",
    [
        "monetary_total",
        "monetary_average",
        "frequency",
        "average_basket_size",
        "return_rate",
        "purchase_gap_variance",
    ],
)
def test_log_transformation(
    train_frame,
    feature,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    index = preprocessor.feature_names.index(
        feature
    )

    expected = np.log1p(
        train_frame[feature].to_numpy(
            dtype=np.float64
        )
    ).mean()

    assert preprocessor.scaler.mean_[index] == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "feature",
    [
        "purchase_frequency_trend",
        "discount_sensitivity",
    ],
)
def test_non_log_transformation(
    train_frame,
    feature,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    index = preprocessor.feature_names.index(
        feature
    )

    expected = train_frame[feature].mean()

    assert preprocessor.scaler.mean_[index] == pytest.approx(
        expected
    )


def test_constant_feature(train_frame):
    frame = train_frame.copy()

    frame["return_rate"] = 0.0

    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(frame)

    index = preprocessor.feature_names.index(
        "return_rate"
    )

    np.testing.assert_array_equal(
        values[:, index],
        np.zeros(4),
    )

    assert preprocessor.scaler.scale_[index] == 1.0


def test_validation_shape(
    train_frame,
    validation_frame,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    values = preprocessor.transform(
        validation_frame
    )

    assert values.shape == (2, 8)


def test_validation_does_not_refit(
    train_frame,
    validation_frame,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    original_mean = preprocessor.scaler.mean_.copy()

    original_scale = preprocessor.scaler.scale_.copy()

    original_variance = preprocessor.scaler.var_.copy()

    original_samples = preprocessor.scaler.n_samples_seen_

    preprocessor.transform(validation_frame)

    np.testing.assert_array_equal(
        original_mean,
        preprocessor.scaler.mean_,
    )

    np.testing.assert_array_equal(
        original_scale,
        preprocessor.scaler.scale_,
    )

    np.testing.assert_array_equal(
        original_variance,
        preprocessor.scaler.var_,
    )

    assert (
        original_samples
        == preprocessor.scaler.n_samples_seen_
    )


def test_validation_uses_training_statistics(
    train_frame,
    validation_frame,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    values = preprocessor.transform(
        validation_frame
    )

    index = preprocessor.feature_names.index(
        "monetary_total"
    )

    expected = (
        np.log1p(
            validation_frame["monetary_total"]
            .to_numpy(dtype=np.float64)
        )
        - preprocessor.scaler.mean_[index]
    ) / preprocessor.scaler.scale_[index]

    np.testing.assert_allclose(
        values[:, index],
        expected,
        atol=1e-6,
    )


def test_transform_preserves_row_order(train_frame):
    preprocessor = AutoencoderPreprocessor()

    original = preprocessor.fit_transform(
        train_frame
    )

    reversed_values = preprocessor.transform(
        train_frame.iloc[::-1]
    )

    np.testing.assert_array_equal(
        reversed_values,
        original[::-1],
    )


def test_column_order_independence(train_frame):
    preprocessor = AutoencoderPreprocessor()

    original = preprocessor.fit_transform(
        train_frame
    )

    reversed_columns = preprocessor.transform(
        train_frame[train_frame.columns[::-1]]
    )

    np.testing.assert_array_equal(
        original,
        reversed_columns,
    )


def test_input_not_modified(train_frame):
    original = train_frame.copy(deep=True)

    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit_transform(train_frame)

    pd.testing.assert_frame_equal(
        train_frame,
        original,
    )


def test_repeated_transform_is_deterministic(
    train_frame,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    first = preprocessor.transform(train_frame)

    second = preprocessor.transform(train_frame)

    np.testing.assert_array_equal(
        first,
        second,
    )


@pytest.mark.parametrize(
    "column",
    [
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    ],
)
def test_target_leakage_rejected(
    train_frame,
    column,
):
    frame = train_frame.assign(
        **{column: 1}
    )

    preprocessor = AutoencoderPreprocessor()

    with pytest.raises(ValueError):
        preprocessor.fit(frame)


@pytest.mark.parametrize(
    "invalid",
    [np.nan, np.inf, -np.inf, -1.0],
)
def test_invalid_log_values(
    train_frame,
    invalid,
):
    frame = train_frame.copy()

    frame.loc[0, "monetary_total"] = invalid

    preprocessor = AutoencoderPreprocessor()

    with pytest.raises(ValueError):
        preprocessor.fit(frame)


def test_missing_feature(train_frame):
    frame = train_frame.drop(
        columns="frequency"
    )

    preprocessor = AutoencoderPreprocessor()

    with pytest.raises(ValueError):
        preprocessor.fit(frame)


def test_empty_input(train_frame):
    preprocessor = AutoencoderPreprocessor()

    with pytest.raises(ValueError):
        preprocessor.fit(train_frame.iloc[:0])


def test_negative_trend_allowed(train_frame):
    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(train_frame)

    assert np.isfinite(values).all()


def test_return_rate_above_one_allowed(train_frame):
    frame = train_frame.copy()

    frame.loc[0, "return_rate"] = 2.761468

    preprocessor = AutoencoderPreprocessor()

    values = preprocessor.fit_transform(frame)

    assert np.isfinite(values).all()


def test_feature_configuration_change(
    train_frame,
    monkeypatch,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    monkeypatch.setattr(
        module,
        "get_autoencoder_features",
        lambda: list(
            reversed(preprocessor.feature_names)
        ),
    )

    with pytest.raises(
        ValueError,
        match="feature configuration changed",
    ):
        preprocessor.transform(train_frame)


def test_log_configuration_change(
    train_frame,
    monkeypatch,
):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    monkeypatch.setattr(
        module,
        "get_log_features",
        lambda: [],
    )

    with pytest.raises(
        ValueError,
        match="log configuration changed",
    ):
        preprocessor.transform(train_frame)


def test_float32_overflow_rejected(train_frame):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    frame = train_frame.copy()

    frame.loc[
        0,
        "purchase_frequency_trend",
    ] = 1e100

    with pytest.raises(
        ValueError,
        match="Non-finite standardized",
    ):
        preprocessor.transform(frame)


def test_build_partition(train_frame):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    partition = build_autoencoder_partition(
        train_frame,
        preprocessor,
    )

    assert isinstance(
        partition,
        AutoencoderPartition,
    )

    assert len(partition) == 4

    assert partition.features.shape == (4, 8)

    assert partition.features.dtype == torch.float32

    assert partition.features.device.type == "cpu"


def test_partition_customer_alignment(train_frame):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    partition = build_autoencoder_partition(
        train_frame.iloc[::-1],
        preprocessor,
    )

    assert partition.customer_ids == (
        1001, 1002, 1003, 1004
    )

    np.testing.assert_array_equal(
        partition.features.numpy(),
        preprocessor.transform(train_frame),
    )


def test_partition_finite_tensor(train_frame):
    preprocessor = AutoencoderPreprocessor()

    preprocessor.fit(train_frame)

    partition = build_autoencoder_partition(
        train_frame,
        preprocessor,
    )

    assert torch.isfinite(
        partition.features
    ).all().item()


def test_prepare_partitions(raw_data):
    result = prepare_autoencoder_partitions(
        raw_data
    )

    assert isinstance(
        result,
        AutoencoderPreparedData,
    )

    assert result.train.features.shape == (4, 8)

    assert result.validation.features.shape == (2, 8)

    assert result.test_customer_count == 2


def test_prepared_customer_isolation(raw_data):
    result = prepare_autoencoder_partitions(
        raw_data
    )

    assert set(
        result.train.customer_ids
    ).isdisjoint(
        result.validation.customer_ids
    )

    assert not hasattr(result, "test")


def test_prepared_scaler_fitted_only_on_training(
    raw_data,
):
    result = prepare_autoencoder_partitions(
        raw_data
    )

    assert result.preprocessor.training_customers_ == 4

    assert result.preprocessor.scaler.n_samples_seen_ == 4

    independent = AutoencoderPreprocessor()

    independent.fit(raw_data.train)

    np.testing.assert_array_equal(
        result.preprocessor.scaler.mean_,
        independent.scaler.mean_,
    )

    np.testing.assert_array_equal(
        result.preprocessor.scaler.scale_,
        independent.scaler.scale_,
    )


def test_validation_changes_do_not_affect_training(
    raw_data,
):
    first = prepare_autoencoder_partitions(
        raw_data
    )

    changed_validation = raw_data.validation.copy()

    changed_validation["monetary_total"] *= 100

    changed = AutoencoderRawData(
        train=raw_data.train,
        validation=changed_validation,
        test_customer_count=2,
    )

    second = prepare_autoencoder_partitions(
        changed
    )

    assert torch.equal(
        first.train.features,
        second.train.features,
    )

    np.testing.assert_array_equal(
        first.preprocessor.scaler.mean_,
        second.preprocessor.scaler.mean_,
    )

    assert not torch.equal(
        first.validation.features,
        second.validation.features,
    )


def test_overlapping_customers(raw_data):
    raw_data.validation.loc[
        0,
        "customer_id",
    ] = 1001

    with pytest.raises(
        ValueError,
        match="Customer leakage",
    ):
        prepare_autoencoder_partitions(
            raw_data
        )


def test_invalid_raw_data_type():
    with pytest.raises(TypeError):
        prepare_autoencoder_partitions({})


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, 1.5, "2", None],
)
def test_invalid_reserved_count(
    raw_data,
    invalid,
):
    raw_data.test_customer_count = invalid

    with pytest.raises(ValueError):
        prepare_autoencoder_partitions(
            raw_data
        )


def test_preparation_does_not_modify_inputs(
    raw_data,
):
    original_train = raw_data.train.copy(deep=True)

    original_validation = raw_data.validation.copy(
        deep=True
    )

    prepare_autoencoder_partitions(raw_data)

    pd.testing.assert_frame_equal(
        raw_data.train,
        original_train,
    )

    pd.testing.assert_frame_equal(
        raw_data.validation,
        original_validation,
    )


def test_load_prepared_data(
    monkeypatch,
    raw_data,
):
    monkeypatch.setattr(
        module,
        "load_autoencoder_raw_data",
        lambda: raw_data,
    )

    result = load_autoencoder_prepared_data()

    assert len(result.train) == 4

    assert len(result.validation) == 2