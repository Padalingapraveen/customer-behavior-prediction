
"""Tests for leakage-safe ANN cross-validation."""



import numpy as np
import pandas as pd
import pytest
import torch

from src.models import ann_cross_validation as cv

from src.models.ann_dataset import ANNPartition

from src.models.dataset import get_predictor_columns




@pytest.fixture
def customer_frame() -> pd.DataFrame:
    """Create synthetic customers using the configured predictors."""

    rng = np.random.default_rng(42)

    size = 100

    frame = pd.DataFrame(
        {
            name: rng.uniform(1, 10, size)
            for name in get_predictor_columns()
        }
    )

    frame["customer_id"] = np.arange(
        10000, 10000 + size
    )

    frame["prediction_date"] = pd.Timestamp(
        "2011-09-01"
    )

    frame["churn_label"] = np.arange(size) % 2

    frame["country"] = "United Kingdom"

    frame["recency_days"] = np.where(
        frame["churn_label"] == 1,
        100.0,
        5.0,
    )

    frame["frequency"] = np.where(
        frame["churn_label"] == 1,
        2.0,
        10.0,
    )

    return frame


@pytest.fixture
def tensor_partition() -> ANNPartition:
    """Create a small binary classification tensor partition."""

    generator = torch.Generator().manual_seed(42)

    features = torch.randn(
        64, 5, generator=generator
    )

    labels = (
        torch.arange(64) % 2
    ).float()

    features[:, 0] = labels * 4 - 2

    return ANNPartition(
        features=features,
        labels=labels,
        customer_ids=tuple(range(64)),
    )


@pytest.mark.parametrize(
    "n_splits",
    [0, 1, -1, True, 2.5, "5", None],
)
def test_invalid_fold_count(n_splits) -> None:

    with pytest.raises(ValueError):
        cv.validate_cv_settings(
            n_splits, 0.15, True, 42
        )


@pytest.mark.parametrize(
    "validation_size",
    [
        0,
        1,
        -0.1,
        1.1,
        True,
        float("nan"),
        float("inf"),
        "0.15",
        None,
    ],
)
def test_invalid_validation_size(
    validation_size,
) -> None:

    with pytest.raises(ValueError):
        cv.validate_cv_settings(
            5, validation_size, True, 42
        )


@pytest.mark.parametrize(
    "shuffle",
    [1, 0, "true", None],
)
def test_invalid_shuffle(shuffle) -> None:

    with pytest.raises(ValueError):
        cv.validate_cv_settings(
            5, 0.15, shuffle, 42
        )


def test_valid_configuration() -> None:

    cv.validate_cv_settings(
        5, 0.15, True, 42
    )


def test_inner_split_sizes(
    customer_frame,
) -> None:

    train, validation = cv.split_inner_training(
        customer_frame,
        validation_size=0.15,
        seed=42,
    )

    assert len(train) == 85
    assert len(validation) == 15


def test_inner_split_disjoint(
    customer_frame,
) -> None:

    train, validation = cv.split_inner_training(
        customer_frame, 0.15, 42
    )

    train_ids = set(train["customer_id"])

    validation_ids = set(
        validation["customer_id"]
    )

    assert not train_ids & validation_ids

    assert train_ids | validation_ids == set(
        customer_frame["customer_id"]
    )


def test_inner_split_stratification(
    customer_frame,
) -> None:

    train, validation = cv.split_inner_training(
        customer_frame, 0.15, 42
    )

    assert train["churn_label"].nunique() == 2

    assert validation["churn_label"].nunique() == 2

    assert abs(
        train["churn_label"].mean()
        - validation["churn_label"].mean()
    ) < 0.1


def test_inner_split_reproducible(
    customer_frame,
) -> None:

    first = cv.split_inner_training(
        customer_frame, 0.15, 42
    )

    second = cv.split_inner_training(
        customer_frame, 0.15, 42
    )

    pd.testing.assert_frame_equal(
        first[0], second[0]
    )

    pd.testing.assert_frame_equal(
        first[1], second[1]
    )


@pytest.mark.parametrize(
    "epochs",
    [0, -1, True, 1.5, "3", None],
)
def test_invalid_fixed_epochs(
    tensor_partition,
    epochs,
) -> None:

    with pytest.raises(ValueError):

        cv.fit_fixed_epochs(
            tensor_partition,
            epochs=epochs,
            seed=42,
        )


def test_fixed_epoch_training(
    tensor_partition,
) -> None:

    model, device = cv.fit_fixed_epochs(
        tensor_partition,
        epochs=2,
        seed=42,
    )

    assert device.type == "cpu"

    assert not model.training

    assert all(
        torch.isfinite(parameter).all()
        for parameter in model.parameters()
    )


def test_fixed_epoch_reproducibility(
    tensor_partition,
) -> None:

    first, _ = cv.fit_fixed_epochs(
        tensor_partition, 2, 42
    )

    second, _ = cv.fit_fixed_epochs(
        tensor_partition, 2, 42
    )

    for name, value in first.state_dict().items():

        assert torch.equal(
            value,
            second.state_dict()[name],
        )


def test_exact_fixed_epoch_count(
    tensor_partition,
    monkeypatch,
) -> None:

    calls = []

    original = cv.train_one_epoch

    def tracked_epoch(*args, **kwargs):

        calls.append(1)

        return original(*args, **kwargs)

    monkeypatch.setattr(
        cv,
        "train_one_epoch",
        tracked_epoch,
    )

    cv.fit_fixed_epochs(
        tensor_partition,
        epochs=3,
        seed=42,
    )

    assert len(calls) == 3


@pytest.fixture
def valid_oof(
    customer_frame,
) -> pd.DataFrame:
    """Create correctly aligned synthetic OOF predictions."""

    actual = customer_frame[
        "churn_label"
    ].to_numpy()

    probabilities = np.where(
        actual == 1,
        0.8,
        0.2,
    )

    return pd.DataFrame(
        {
            "customer_id": customer_frame["customer_id"],
            "fold": np.arange(len(actual)) % 5 + 1,
            "actual": actual,
            "probability": probabilities,
            "predicted": actual,
        }
    )


def test_valid_oof_predictions(
    valid_oof,
    customer_frame,
) -> None:

    cv.validate_oof_predictions(
        valid_oof,
        customer_frame,
        n_splits=5,
        threshold=0.5,
    )


def test_missing_oof_column(
    valid_oof,
    customer_frame,
) -> None:

    with pytest.raises(ValueError):

        cv.validate_oof_predictions(
            valid_oof.drop(columns="actual"),
            customer_frame,
            5,
            0.5,
        )


def test_missing_oof_customer(
    valid_oof,
    customer_frame,
) -> None:

    with pytest.raises(ValueError):

        cv.validate_oof_predictions(
            valid_oof.iloc[:-1],
            customer_frame,
            5,
            0.5,
        )


def test_duplicate_oof_customer(
    valid_oof,
    customer_frame,
) -> None:

    valid_oof.loc[1, "customer_id"] = (
        valid_oof.loc[0, "customer_id"]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        cv.validate_oof_predictions(
            valid_oof,
            customer_frame,
            5,
            0.5,
        )


def test_unknown_oof_customer(
    valid_oof,
    customer_frame,
) -> None:

    valid_oof.loc[0, "customer_id"] = 999999

    with pytest.raises(
        ValueError,
        match="identifiers do not match",
    ):

        cv.validate_oof_predictions(
            valid_oof,
            customer_frame,
            5,
            0.5,
        )


def test_missing_fold(
    valid_oof,
    customer_frame,
) -> None:

    valid_oof["fold"] = 1

    with pytest.raises(
        ValueError,
        match="fold coverage",
    ):

        cv.validate_oof_predictions(
            valid_oof,
            customer_frame,
            5,
            0.5,
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_oof_probability(
    valid_oof,
    customer_frame,
    probability,
) -> None:

    valid_oof.loc[0, "probability"] = probability

    with pytest.raises(
        ValueError,
        match="Invalid OOF probabilities",
    ):

        cv.validate_oof_predictions(
            valid_oof,
            customer_frame,
            5,
            0.5,
        )


def test_incorrect_oof_actual(
    valid_oof,
    customer_frame,
) -> None:

    valid_oof.loc[0, "actual"] = 1

    with pytest.raises(
        ValueError,
        match="actual labels",
    ):

        cv.validate_oof_predictions(
            valid_oof,
            customer_frame,
            5,
            0.5,
        )


def test_incorrect_oof_prediction(
    valid_oof,
    customer_frame,
) -> None:

    valid_oof.loc[0, "predicted"] = 1

    with pytest.raises(
        ValueError,
        match="predicted labels",
    ):

        cv.validate_oof_predictions(
            valid_oof,
            customer_frame,
            5,
            0.5,
        )


def test_outer_customer_overlap_rejected(
    customer_frame,
) -> None:

    with pytest.raises(
        ValueError,
        match="leakage",
    ):

        cv.run_cv_fold(
            outer_train=customer_frame.iloc[:80],
            outer_evaluation=customer_frame.iloc[70:],
            fold=1,
            validation_size=0.15,
            seed=42,
            threshold=0.5,
        )


def test_fold_training_isolation(
    customer_frame,
    monkeypatch,
) -> None:

    outer_train = customer_frame.iloc[:80].copy()

    outer_evaluation = customer_frame.iloc[80:].copy()

    evaluation_ids = set(
        outer_evaluation["customer_id"]
    )

    preparation_calls = []

    original_prepare = cv.prepare_ann_partitions

    def tracked_prepare(train, validation):

        train_ids = set(train["customer_id"])

        validation_ids = set(
            validation["customer_id"]
        )

        assert not train_ids & evaluation_ids

        preparation_calls.append(
            (train_ids, validation_ids)
        )

        return original_prepare(
            train, validation
        )

    monkeypatch.setattr(
        cv,
        "prepare_ann_partitions",
        tracked_prepare,
    )

    original_fit = cv.fit_ann

    def short_fit(*args, **kwargs):

        kwargs["max_epochs"] = 2

        return original_fit(
            *args, **kwargs
        )

    monkeypatch.setattr(
        cv,
        "fit_ann",
        short_fit,
    )

    record, predictions = cv.run_cv_fold(
        outer_train=outer_train,
        outer_evaluation=outer_evaluation,
        fold=1,
        validation_size=0.15,
        seed=42,
        threshold=0.5,
    )

    assert len(preparation_calls) == 2

    inner_train_ids, inner_validation_ids = (
        preparation_calls[0]
    )

    assert not inner_train_ids & inner_validation_ids

    assert not inner_validation_ids & evaluation_ids

    outer_train_ids, outer_validation_ids = (
        preparation_calls[1]
    )

    assert outer_train_ids == set(
        outer_train["customer_id"]
    )

    assert outer_validation_ids == evaluation_ids

    assert set(
        predictions["customer_id"]
    ) == evaluation_ids

    assert record["best_epoch"] in [1, 2]

    assert record["outer_evaluation_customers"] == 20


def test_complete_cross_validation(
    customer_frame,
    monkeypatch,
) -> None:

    original_fit = cv.fit_ann

    def short_fit(*args, **kwargs):

        kwargs["max_epochs"] = 2

        return original_fit(
            *args, **kwargs
        )

    monkeypatch.setattr(
        cv,
        "fit_ann",
        short_fit,
    )

    result = cv.run_ann_cross_validation(
        customer_frame
    )

    assert len(result.fold_results) == 5

    assert len(result.oof_predictions) == 100

    assert result.oof_predictions[
        "customer_id"
    ].nunique() == 100

    assert result.fold_results[
        "outer_evaluation_customers"
    ].sum() == 100

    assert result.roc_auc_mean == pytest.approx(
        result.fold_results["roc_auc"].mean()
    )

    assert result.roc_auc_std == pytest.approx(
        result.fold_results["roc_auc"].std(ddof=0)
    )

    assert 0 <= result.roc_auc_mean <= 1

    assert 0 <= result.recall_mean <= 1

    assert 0 <= result.oof_metrics["roc_auc"] <= 1

    assert result.cv_seconds > 0


def test_insufficient_minority_customers(
    customer_frame,
) -> None:

    customer_frame["churn_label"] = 0

    customer_frame.loc[:2, "churn_label"] = 1

    with pytest.raises(
        ValueError,
        match="Insufficient customers",
    ):

        cv.run_ann_cross_validation(
            customer_frame
        )


def test_default_loader_uses_training_only(
    customer_frame,
    monkeypatch,
) -> None:

    original_validation = customer_frame.copy()

    original_validation["customer_id"] += 100000

    monkeypatch.setattr(
        cv,
        "load_ann_training_frames",
        lambda: (
            customer_frame,
            original_validation,
        ),
    )

    def fake_fold(
        outer_train,
        outer_evaluation,
        fold,
        validation_size,
        seed,
        threshold,
    ):

        actual = outer_evaluation[
            "churn_label"
        ].to_numpy()

        probabilities = np.where(
            actual == 1, 0.8, 0.2
        )

        metrics = cv.evaluate_classification(
            actual,
            probabilities,
            threshold,
        )

        predictions = pd.DataFrame(
            {
                "customer_id": outer_evaluation[
                    "customer_id"
                ].to_numpy(),
                "fold": fold,
                "actual": actual,
                "probability": probabilities,
                "predicted": actual,
            }
        )

        return {
            "fold": fold,
            **metrics,
        }, predictions

    monkeypatch.setattr(
        cv,
        "run_cv_fold",
        fake_fold,
    )

    result = cv.run_ann_cross_validation()

    assert set(
        result.oof_predictions["customer_id"]
    ) == set(customer_frame["customer_id"])

    assert not set(
        result.oof_predictions["customer_id"]
    ) & set(original_validation["customer_id"])


def test_fixed_epoch_training_no_validation(
    tensor_partition,
    monkeypatch,
) -> None:

    def forbidden_evaluation(*args, **kwargs):

        pytest.fail(
            "Fixed-epoch training must not evaluate validation data"
        )

    monkeypatch.setattr(
        cv,
        "evaluate_ann",
        forbidden_evaluation,
    )

    cv.fit_fixed_epochs(
        tensor_partition,
        epochs=2,
        seed=42,
    )
