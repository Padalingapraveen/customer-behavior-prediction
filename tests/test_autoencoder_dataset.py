"""Tests for leakage-safe autoencoder dataset preparation."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.models import autoencoder_dataset as module
from src.models.autoencoder_dataset import (
    AutoencoderRawData,
    get_autoencoder_features,
    get_log_features,
    load_autoencoder_raw_data,
    normalize_customer_keys,
    prepare_autoencoder_frames,
    validate_autoencoder_frame,
    validate_autoencoder_manifest,
)
from src.utils.config import load_config


@pytest.fixture
def historical_features() -> pd.DataFrame:
    """Create historical customer features for six customers."""

    return pd.DataFrame(
        {
            "customer_id": [
                1001, 1002, 1003, 1004, 1005, 1006
            ],
            "prediction_date": ["2011-09-01"] * 6,
            "monetary_total": [
                100.0, 200.0, 300.0, 400.0, 500.0, 600.0
            ],
            "monetary_average": [
                50.0, 100.0, 100.0, 100.0, 100.0, 100.0
            ],
            "frequency": [2, 2, 3, 4, 5, 6],
            "average_basket_size": [
                5.0, 6.0, 7.0, 8.0, 9.0, 10.0
            ],
            "return_rate": [
                0.0, 0.1, 0.0, 0.2, 0.0, 0.3
            ],
            "purchase_frequency_trend": [
                -0.5, 0.0, 0.5, 1.0, -1.0, 0.2
            ],
            "purchase_gap_variance": [
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0
            ],
            "discount_sensitivity": [
                0.0, 0.1, 0.2, 0.3, 0.4, 0.5
            ],
        }
    )


@pytest.fixture
def manifest() -> pd.DataFrame:
    """Create disjoint historical customer partitions."""

    return pd.DataFrame(
        {
            "customer_id": [
                1001, 1002, 1003, 1004, 1005, 1006
            ],
            "prediction_date": ["2011-09-01"] * 6,
            "split": [
                "train",
                "train",
                "train",
                "validation",
                "validation",
                "test",
            ],
        }
    )


def test_configured_features():
    features = get_autoencoder_features()

    assert len(features) == 8
    assert len(set(features)) == 8


def test_log_features():
    features = get_log_features()

    assert len(features) == 6

    assert set(features).issubset(
        get_autoencoder_features()
    )


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        "frequency",
        ["frequency", "frequency"],
        ["customer_id"],
        ["prediction_date"],
        ["churn_label"],
        ["future_clv"],
        ["next_purchase_days"],
        ["next_purchase_category"],
        ["unknown_feature"],
        [123],
        [""],
    ],
)
def test_invalid_feature_configuration(
    monkeypatch,
    invalid,
):
    config = deepcopy(load_config())

    config["modeling"]["autoencoder"]["features"] = invalid

    monkeypatch.setattr(
        module,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        get_autoencoder_features()


@pytest.mark.parametrize(
    "invalid",
    [
        "frequency",
        [123],
        ["frequency", "frequency"],
        ["unknown_feature"],
        ["future_clv"],
    ],
)
def test_invalid_log_configuration(
    monkeypatch,
    invalid,
):
    config = deepcopy(load_config())

    config["modeling"]["autoencoder"][
        "log_transform"
    ] = invalid

    monkeypatch.setattr(
        module,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        get_log_features()


def test_normalize_keys(historical_features):
    result = normalize_customer_keys(
        historical_features
    )

    assert result["customer_id"].dtype == np.int64

    assert pd.api.types.is_datetime64_any_dtype(
        result["prediction_date"]
    )


def test_invalid_frame_type():
    with pytest.raises(TypeError):
        normalize_customer_keys([])


def test_empty_frame(historical_features):
    with pytest.raises(ValueError):
        normalize_customer_keys(
            historical_features.iloc[:0]
        )


@pytest.mark.parametrize(
    "column",
    ["customer_id", "prediction_date"],
)
def test_missing_key(historical_features, column):
    frame = historical_features.drop(columns=column)

    with pytest.raises(ValueError):
        normalize_customer_keys(frame)


@pytest.mark.parametrize(
    "column",
    ["customer_id", "prediction_date"],
)
def test_null_key(historical_features, column):
    frame = historical_features.copy()

    frame.loc[0, column] = None

    with pytest.raises(ValueError):
        normalize_customer_keys(frame)


@pytest.mark.parametrize(
    "invalid",
    [0, -1, 1001.5, np.inf, -np.inf, "invalid"],
)
def test_invalid_customer_id(
    historical_features,
    invalid,
):
    frame = historical_features.copy()

    frame["customer_id"] = frame[
        "customer_id"
    ].astype(object)

    frame.loc[0, "customer_id"] = invalid

    with pytest.raises(ValueError):
        normalize_customer_keys(frame)


def test_duplicate_customer(historical_features):
    frame = historical_features.copy()

    frame.loc[1, "customer_id"] = 1001

    with pytest.raises(ValueError):
        normalize_customer_keys(frame)


def test_duplicate_columns(historical_features):
    frame = pd.concat(
        [
            historical_features,
            historical_features[["frequency"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError):
        normalize_customer_keys(frame)


@pytest.mark.parametrize(
    "date",
    ["2011-09-02", "2011-08-31", "invalid-date"],
)
def test_invalid_prediction_date(
    historical_features,
    date,
):
    frame = historical_features.copy()

    frame.loc[0, "prediction_date"] = date

    with pytest.raises(ValueError):
        normalize_customer_keys(frame)


def test_validate_historical_frame(historical_features):
    result = validate_autoencoder_frame(
        historical_features
    )

    assert result.shape == (6, 10)

    assert result.columns.tolist() == [
        "customer_id",
        "prediction_date",
        *get_autoencoder_features(),
    ]


def test_sorted_customers(historical_features):
    frame = historical_features.iloc[::-1]

    result = validate_autoencoder_frame(frame)

    assert result["customer_id"].is_monotonic_increasing


def test_missing_feature(historical_features):
    frame = historical_features.drop(
        columns="monetary_total"
    )

    with pytest.raises(ValueError):
        validate_autoencoder_frame(frame)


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
    historical_features,
    column,
):
    frame = historical_features.assign(
        **{column: 1}
    )

    with pytest.raises(ValueError):
        validate_autoencoder_frame(frame)


@pytest.mark.parametrize(
    "invalid",
    [np.nan, np.inf, -np.inf, "invalid"],
)
def test_invalid_numeric_feature(
    historical_features,
    invalid,
):
    frame = historical_features.copy()

    frame["monetary_total"] = frame[
        "monetary_total"
    ].astype(object)

    frame.loc[0, "monetary_total"] = invalid

    with pytest.raises(ValueError):
        validate_autoencoder_frame(frame)


@pytest.mark.parametrize(
    "column",
    [
        "monetary_total",
        "monetary_average",
        "frequency",
        "average_basket_size",
        "return_rate",
        "purchase_gap_variance",
    ],
)
def test_negative_log_feature(
    historical_features,
    column,
):
    frame = historical_features.copy()

    frame.loc[0, column] = -1

    with pytest.raises(ValueError):
        validate_autoencoder_frame(frame)


def test_negative_trend_allowed(historical_features):
    result = validate_autoencoder_frame(
        historical_features
    )

    assert (
        result["purchase_frequency_trend"] < 0
    ).any()


def test_extra_historical_columns_removed(
    historical_features,
):
    frame = historical_features.assign(
        historical_clv=100.0
    )

    result = validate_autoencoder_frame(frame)

    assert "historical_clv" not in result.columns


def test_input_frame_not_modified(historical_features):
    original = historical_features.copy(deep=True)

    validate_autoencoder_frame(historical_features)

    pd.testing.assert_frame_equal(
        historical_features,
        original,
    )


def test_valid_manifest(manifest):
    result = validate_autoencoder_manifest(manifest)

    assert set(result["split"]) == {
        "train",
        "validation",
        "test",
    }


def test_missing_manifest_split(manifest):
    frame = manifest.drop(columns="split")

    with pytest.raises(ValueError):
        validate_autoencoder_manifest(frame)


def test_extra_manifest_column(manifest):
    frame = manifest.assign(unexpected=1)

    with pytest.raises(ValueError):
        validate_autoencoder_manifest(frame)


@pytest.mark.parametrize(
    "invalid",
    ["unknown", None, ""],
)
def test_invalid_manifest_assignment(
    manifest,
    invalid,
):
    frame = manifest.copy()

    frame.loc[0, "split"] = invalid

    with pytest.raises(ValueError):
        validate_autoencoder_manifest(frame)


def test_missing_partition(manifest):
    frame = manifest.loc[
        manifest["split"].ne("test")
    ]

    with pytest.raises(ValueError):
        validate_autoencoder_manifest(frame)


def test_duplicate_manifest_customer(manifest):
    frame = manifest.copy()

    frame.loc[1, "customer_id"] = 1001

    with pytest.raises(ValueError):
        validate_autoencoder_manifest(frame)


def test_prepare_partitions(
    historical_features,
    manifest,
):
    result = prepare_autoencoder_frames(
        historical_features,
        manifest,
    )

    assert isinstance(result, AutoencoderRawData)

    assert len(result.train) == 3

    assert len(result.validation) == 2

    assert result.test_customer_count == 1


def test_partition_customer_alignment(
    historical_features,
    manifest,
):
    result = prepare_autoencoder_frames(
        historical_features,
        manifest,
    )

    assert result.train["customer_id"].tolist() == [
        1001, 1002, 1003
    ]

    assert result.validation["customer_id"].tolist() == [
        1004, 1005
    ]


def test_partition_isolation(
    historical_features,
    manifest,
):
    result = prepare_autoencoder_frames(
        historical_features,
        manifest,
    )

    train_ids = set(result.train["customer_id"])

    validation_ids = set(
        result.validation["customer_id"]
    )

    assert train_ids.isdisjoint(validation_ids)

    assert 1006 not in train_ids

    assert 1006 not in validation_ids

    assert not hasattr(result, "test")


def test_test_values_not_validated(
    historical_features,
    manifest,
):
    frame = historical_features.copy()

    frame.loc[
        frame["customer_id"].eq(1006),
        "monetary_total",
    ] = np.nan

    result = prepare_autoencoder_frames(
        frame,
        manifest,
    )

    assert len(result.train) == 3

    assert len(result.validation) == 2


def test_invalid_validation_value_rejected(
    historical_features,
    manifest,
):
    frame = historical_features.copy()

    frame.loc[
        frame["customer_id"].eq(1004),
        "monetary_total",
    ] = np.nan

    with pytest.raises(ValueError):
        prepare_autoencoder_frames(
            frame,
            manifest,
        )


def test_manifest_key_mismatch(
    historical_features,
    manifest,
):
    frame = manifest.copy()

    frame.loc[0, "customer_id"] = 9999

    with pytest.raises(ValueError):
        prepare_autoencoder_frames(
            historical_features,
            frame,
        )


def test_missing_historical_customer(
    historical_features,
    manifest,
):
    with pytest.raises(ValueError):
        prepare_autoencoder_frames(
            historical_features.iloc[:-1],
            manifest,
        )


def test_prepare_rejects_target(
    historical_features,
    manifest,
):
    frame = historical_features.assign(
        churn_label=1
    )

    with pytest.raises(ValueError):
        prepare_autoencoder_frames(
            frame,
            manifest,
        )


def test_prepare_rejects_missing_feature(
    historical_features,
    manifest,
):
    frame = historical_features.drop(
        columns="frequency"
    )

    with pytest.raises(ValueError):
        prepare_autoencoder_frames(
            frame,
            manifest,
        )


def test_prepare_is_order_independent(
    historical_features,
    manifest,
):
    first = prepare_autoencoder_frames(
        historical_features,
        manifest,
    )

    second = prepare_autoencoder_frames(
        historical_features.iloc[::-1],
        manifest.iloc[::-1],
    )

    pd.testing.assert_frame_equal(
        first.train,
        second.train,
    )

    pd.testing.assert_frame_equal(
        first.validation,
        second.validation,
    )


def test_prepare_does_not_modify_inputs(
    historical_features,
    manifest,
):
    original_features = historical_features.copy(
        deep=True
    )

    original_manifest = manifest.copy(deep=True)

    prepare_autoencoder_frames(
        historical_features,
        manifest,
    )

    pd.testing.assert_frame_equal(
        historical_features,
        original_features,
    )

    pd.testing.assert_frame_equal(
        manifest,
        original_manifest,
    )


def test_load_from_csv(
    tmp_path,
    monkeypatch,
    historical_features,
    manifest,
):
    config = load_config()

    features_name = config["features"]["output"][
        "advanced_customer_features"
    ]

    manifest_name = config["modeling"]["output"][
        "split_manifest"
    ]

    historical_features.to_csv(
        tmp_path / features_name,
        index=False,
    )

    manifest.to_csv(
        tmp_path / manifest_name,
        index=False,
    )

    monkeypatch.setattr(
        module,
        "get_project_path",
        lambda _: tmp_path,
    )

    result = load_autoencoder_raw_data()

    assert len(result.train) == 3

    assert len(result.validation) == 2

    assert result.test_customer_count == 1

    assert len(list(tmp_path.iterdir())) == 2


def test_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(
        module,
        "get_project_path",
        lambda _: tmp_path,
    )

    with pytest.raises(FileNotFoundError):
        load_autoencoder_raw_data()


def test_missing_manifest_file(
    tmp_path,
    monkeypatch,
    historical_features,
):
    config = load_config()

    features_name = config["features"]["output"][
        "advanced_customer_features"
    ]

    historical_features.to_csv(
        tmp_path / features_name,
        index=False,
    )

    monkeypatch.setattr(
        module,
        "get_project_path",
        lambda _: tmp_path,
    )

    with pytest.raises(FileNotFoundError):
        load_autoencoder_raw_data()