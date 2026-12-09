
"""Tests for leakage-safe ANN dataset preparation."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.ann_dataset import (
    create_ann_partition,
    load_ann_data,
    prepare_ann_partitions,
    to_feature_tensor,
    to_label_tensor,
    validate_ann_frame,
    validate_partition_pair,
)
from src.models.dataset import get_predictor_columns


@pytest.fixture
def customer_frames() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """Create synthetic historical customer records."""

    rng = np.random.default_rng(42)

    size = 20

    data = {
        column: rng.uniform(0.1, 10, size)
        for column in get_predictor_columns()
    }

    frame = pd.DataFrame(data)

    frame["customer_id"] = np.arange(
        10000,
        10000 + size,
    )

    frame["prediction_date"] = pd.Timestamp(
        "2011-09-01"
    )

    frame["country"] = "United Kingdom"

    frame["churn_label"] = np.tile(
        [0, 1],
        size // 2,
    )

    frame["future_clv"] = 100.0
    frame["next_purchase_days"] = 10.0
    frame["next_purchase_category"] = "other"

    train = frame.iloc[:14].copy()

    validation = frame.iloc[14:].copy()

    return train, validation


def test_feature_tensor_conversion() -> None:
    array = np.ones((10, 5))

    tensor = to_feature_tensor(array)

    assert tensor.shape == (10, 5)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"


def test_feature_tensor_independent_copy() -> None:
    array = np.ones(
        (5, 3),
        dtype=np.float32,
    )

    tensor = to_feature_tensor(array)

    array[0, 0] = 100

    assert tensor[0, 0].item() == 1


@pytest.mark.parametrize(
    "array",
    [
        np.ones(5),
        np.ones((2, 3, 4)),
        np.empty((0, 5)),
        np.empty((5, 0)),
        np.array([[float("nan")]]),
        np.array([[float("inf")]]),
    ],
)
def test_invalid_feature_arrays(
    array: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        to_feature_tensor(array)


def test_label_tensor_conversion() -> None:
    labels = pd.Series([0, 1, 1, 0])

    tensor = to_label_tensor(labels)

    assert tensor.shape == (4,)
    assert tensor.dtype == torch.float32

    assert tensor.tolist() == [
        0.0, 1.0, 1.0, 0.0
    ]


@pytest.mark.parametrize(
    "labels",
    [
        np.array([]),
        np.array([[0, 1]]),
        np.array([0, 2]),
        np.array([-1, 1]),
        np.array([0, float("nan")]),
        np.array([0, float("inf")]),
    ],
)
def test_invalid_label_arrays(
    labels: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        to_label_tensor(labels)


def test_valid_customer_frame(
    customer_frames,
) -> None:
    train, _ = customer_frames

    validate_ann_frame(train)


def test_empty_customer_frame(
    customer_frames,
) -> None:
    train, _ = customer_frames

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        validate_ann_frame(train.iloc[:0])


@pytest.mark.parametrize(
    "column",
    [
        "customer_id",
        "prediction_date",
        "churn_label",
    ],
)
def test_missing_required_column(
    customer_frames,
    column: str,
) -> None:
    train, _ = customer_frames

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        validate_ann_frame(
            train.drop(columns=[column])
        )


def test_duplicate_customers(
    customer_frames,
) -> None:
    train, _ = customer_frames

    train = pd.concat(
        [train, train.iloc[:1]]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate customers",
    ):
        validate_ann_frame(train)


def test_missing_customer_id(
    customer_frames,
) -> None:
    train, _ = customer_frames

    train["customer_id"] = (
        train["customer_id"].astype(float)
    )

    train.loc[train.index[0], "customer_id"] = np.nan

    with pytest.raises(
        ValueError,
        match="Missing customer identifiers",
    ):
        validate_ann_frame(train)


def test_invalid_churn_labels(
    customer_frames,
) -> None:
    train, _ = customer_frames

    train.loc[train.index[0], "churn_label"] = 2

    with pytest.raises(
        ValueError,
        match="Invalid churn labels",
    ):
        validate_ann_frame(train)


def test_single_class_partition(
    customer_frames,
) -> None:
    train, _ = customer_frames

    train["churn_label"] = 1

    with pytest.raises(
        ValueError,
        match="Both churn classes",
    ):
        validate_ann_frame(train)


def test_customer_overlap(
    customer_frames,
) -> None:
    train, validation = customer_frames

    validation.loc[
        validation.index[0],
        "customer_id",
    ] = train.iloc[0]["customer_id"]

    with pytest.raises(
        ValueError,
        match="Customer leakage",
    ):
        validate_partition_pair(
            train,
            validation,
        )


def test_create_partition() -> None:
    partition = create_ann_partition(
        np.ones((4, 5)),
        pd.Series([0, 1, 0, 1]),
        pd.Series([100, 101, 102, 103]),
    )

    assert len(partition) == 4
    assert partition.input_dim == 5

    assert partition.customer_ids == (
        100, 101, 102, 103
    )


def test_partition_length_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="counts differ",
    ):
        create_ann_partition(
            np.ones((5, 3)),
            pd.Series([0, 1]),
            pd.Series([100, 101]),
        )


def test_partition_index_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="indices do not match",
    ):
        create_ann_partition(
            np.ones((2, 3)),
            pd.Series([0, 1], index=[0, 1]),
            pd.Series([100, 101], index=[2, 3]),
        )


def test_partition_duplicate_ids() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate customer identifiers",
    ):
        create_ann_partition(
            np.ones((2, 3)),
            pd.Series([0, 1]),
            pd.Series([100, 100]),
        )


def test_partition_missing_ids() -> None:
    with pytest.raises(
        ValueError,
        match="Missing customer identifiers",
    ):
        create_ann_partition(
            np.ones((2, 3)),
            pd.Series([0, 1]),
            pd.Series([100, np.nan]),
        )


def test_prepare_ann_partitions(
    customer_frames,
) -> None:
    train, validation = customer_frames

    result = prepare_ann_partitions(
        train,
        validation,
    )

    assert len(result.train) == len(train)

    assert len(result.validation) == len(
        validation
    )

    assert result.train.input_dim == (
        result.validation.input_dim
    )

    assert result.train.features.dtype == (
        torch.float32
    )

    assert result.validation.labels.dtype == (
        torch.float32
    )

    assert torch.isfinite(
        result.train.features
    ).all()

    assert torch.isfinite(
        result.validation.features
    ).all()


def test_unknown_validation_country(
    customer_frames,
) -> None:
    train, validation = customer_frames

    validation["country"] = "Unseen Country"

    result = prepare_ann_partitions(
        train,
        validation,
    )

    assert result.train.input_dim == (
        result.validation.input_dim
    )

    assert torch.isfinite(
        result.validation.features
    ).all()


def test_validation_does_not_change_training(
    customer_frames,
) -> None:
    train, validation = customer_frames

    original = prepare_ann_partitions(
        train,
        validation,
    )

    changed = validation.copy()

    changed["monetary_total"] = 1_000_000

    changed["recency_days"] = 100_000

    changed["country"] = "Unseen Country"

    modified = prepare_ann_partitions(
        train,
        changed,
    )

    assert torch.equal(
        original.train.features,
        modified.train.features,
    )

    assert not torch.equal(
        original.validation.features,
        modified.validation.features,
    )


def test_targets_do_not_change_features(
    customer_frames,
) -> None:
    train, validation = customer_frames

    original = prepare_ann_partitions(
        train,
        validation,
    )

    changed = validation.copy()

    changed["churn_label"] = (
        1 - changed["churn_label"]
    )

    changed["future_clv"] = 999999

    changed["next_purchase_days"] = 999

    changed["next_purchase_category"] = "changed"

    modified = prepare_ann_partitions(
        train,
        changed,
    )

    assert torch.equal(
        original.validation.features,
        modified.validation.features,
    )

    assert not torch.equal(
        original.validation.labels,
        modified.validation.labels,
    )


def test_original_frames_not_modified(
    customer_frames,
) -> None:
    train, validation = customer_frames

    original_train = train.copy(deep=True)

    original_validation = validation.copy(
        deep=True
    )

    prepare_ann_partitions(
        train,
        validation,
    )

    pd.testing.assert_frame_equal(
        train,
        original_train,
    )

    pd.testing.assert_frame_equal(
        validation,
        original_validation,
    )


def test_customer_order_preserved(
    customer_frames,
) -> None:
    train, validation = customer_frames

    result = prepare_ann_partitions(
        train,
        validation,
    )

    assert result.train.customer_ids == tuple(
        train["customer_id"].tolist()
    )

    assert result.validation.customer_ids == tuple(
        validation["customer_id"].tolist()
    )

    assert result.train.labels.tolist() == (
        train["churn_label"].tolist()
    )


def test_load_ann_data(
    customer_frames,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, validation = customer_frames

    monkeypatch.setattr(
        "src.models.ann_dataset.load_ann_training_frames",
        lambda: (train, validation),
    )

    result = load_ann_data()

    assert len(result.train) == 14
    assert len(result.validation) == 6
