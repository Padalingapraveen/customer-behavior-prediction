
"""Tests for leakage-safe LSTM regression cross-validation."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.models import lstm_cross_validation as cv
from src.models import lstm_trainer
from src.models.lstm_preprocessing import LSTMPreprocessor
from src.utils.config import load_config


@pytest.fixture
def raw_data() -> tuple:
    """Create valid synthetic historical purchase sequences."""

    category = LSTMPreprocessor().categories[0]

    sequences = {}

    for customer_id in range(100, 140):

        length = customer_id % 4 + 1

        sequences[customer_id] = pd.DataFrame(
            {
                "customer_id": [customer_id] * length,
                "purchase_amount": np.arange(
                    1,
                    length + 1,
                    dtype=float,
                ) * customer_id,
                "purchase_gap_days": np.arange(
                    length,
                    dtype=float,
                ),
                "days_before_cutoff": np.arange(
                    length,
                    0,
                    -1,
                    dtype=float,
                ),
                "category": [category] * length,
            }
        )

    targets = pd.Series(
        {
            customer_id: float(customer_id % 60 + 1)
            for customer_id in sequences
        }
    )

    return sequences, targets


@pytest.fixture
def fast_config(monkeypatch) -> dict:
    """Use short training runs for automated tests."""

    config = deepcopy(load_config())

    config["modeling"]["lstm"]["max_epochs"] = 2

    monkeypatch.setattr(
        lstm_trainer,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        cv,
        "load_config",
        lambda: config,
    )

    return config


@pytest.mark.parametrize("folds", [0, 1, True, 2.5])
def test_invalid_fold_count(folds) -> None:
    with pytest.raises(ValueError):
        cv.validate_cv_settings(folds, 0.15, True, 42)


@pytest.mark.parametrize(
    "ratio",
    [0, 1, -0.1, True, float("nan")],
)
def test_invalid_validation_ratio(ratio) -> None:
    with pytest.raises(ValueError):
        cv.validate_cv_settings(5, ratio, True, 42)


def test_invalid_shuffle() -> None:
    with pytest.raises(ValueError):
        cv.validate_cv_settings(5, 0.15, "yes", 42)


def test_invalid_seed() -> None:
    with pytest.raises(ValueError):
        cv.validate_cv_settings(5, 0.15, True, -1)


def test_valid_settings() -> None:
    cv.validate_cv_settings(5, 0.15, True, 42)


def test_valid_training_data(raw_data) -> None:
    cv.validate_training_data(*raw_data)


def test_empty_training_data() -> None:
    with pytest.raises(ValueError):
        cv.validate_training_data(
            {},
            pd.Series(dtype=float),
        )


def test_missing_target(raw_data) -> None:
    sequences, targets = raw_data

    with pytest.raises(ValueError):
        cv.validate_training_data(
            sequences,
            targets.iloc[:-1],
        )


def test_duplicate_targets(raw_data) -> None:
    sequences, targets = raw_data

    duplicate = pd.concat(
        [targets, targets.iloc[:1]]
    )

    with pytest.raises(ValueError):
        cv.validate_training_data(sequences, duplicate)


@pytest.mark.parametrize(
    "value",
    [-1, 90, float("nan"), float("inf")],
)
def test_invalid_targets(raw_data, value) -> None:
    sequences, targets = raw_data

    targets.iloc[0] = value

    with pytest.raises(ValueError):
        cv.validate_training_data(sequences, targets)


def test_raw_partition_alignment(raw_data) -> None:
    sequences, targets = raw_data

    raw = cv.create_raw_partitions(
        sequences,
        targets,
        [100, 101],
        [102, 103],
    )

    assert set(raw.train_sequences) == {100, 101}
    assert set(raw.validation_sequences) == {102, 103}
    assert raw.train_targets.index.tolist() == [100, 101]


def test_overlapping_partitions(raw_data) -> None:
    with pytest.raises(ValueError):
        cv.create_raw_partitions(
            *raw_data,
            [100, 101],
            [101, 102],
        )


def test_duplicate_partition_ids(raw_data) -> None:
    with pytest.raises(ValueError):
        cv.create_raw_partitions(
            *raw_data,
            [100, 100],
            [101, 102],
        )


def test_unknown_customer(raw_data) -> None:
    with pytest.raises(ValueError):
        cv.create_raw_partitions(
            *raw_data,
            [100, 101],
            [999, 102],
        )


def test_empty_partition(raw_data) -> None:
    with pytest.raises(ValueError):
        cv.create_raw_partitions(
            *raw_data,
            [],
            [100, 101],
        )


def test_inner_split_isolation() -> None:
    ids = list(range(100, 140))

    train, validation = cv.split_inner_training(
        ids,
        0.15,
        42,
    )

    assert len(train) == 34
    assert len(validation) == 6
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == set(ids)


def test_inner_split_reproducibility() -> None:
    ids = list(range(100, 140))

    assert cv.split_inner_training(
        ids,
        0.15,
        42,
    ) == cv.split_inner_training(
        ids,
        0.15,
        42,
    )


def test_partial_arguments(raw_data) -> None:
    sequences, targets = raw_data

    with pytest.raises(ValueError):
        cv.run_lstm_cross_validation(
            sequences=sequences,
        )

    with pytest.raises(ValueError):
        cv.run_lstm_cross_validation(
            targets=targets,
        )


def test_insufficient_customers(raw_data) -> None:
    sequences, targets = raw_data

    ids = [100, 101, 102]

    with pytest.raises(ValueError):
        cv.run_lstm_cross_validation(
            {key: sequences[key] for key in ids},
            targets.loc[ids],
        )


def test_complete_cross_validation(
    raw_data,
    fast_config,
) -> None:
    sequences, targets = raw_data

    result = cv.run_lstm_cross_validation(
        sequences,
        targets,
    )

    assert len(result.fold_results) == 5
    assert len(result.oof_predictions) == 40

    assert result.oof_predictions[
        "customer_id"
    ].is_unique

    assert set(
        result.oof_predictions["customer_id"]
    ) == set(targets.index)

    assert result.fold_results[
        "outer_training_customers"
    ].eq(32).all()

    assert result.fold_results[
        "outer_evaluation_customers"
    ].eq(8).all()

    assert result.fold_results[
        "best_epoch"
    ].between(1, 2).all()

    assert np.isfinite(result.mae_mean)
    assert np.isfinite(result.rmse_mean)
    assert np.isfinite(result.r2_mean)

    assert set(result.baseline_oof_metrics) == {
        "mean",
        "median",
    }


def test_fold_preprocessing_isolation(
    raw_data,
    fast_config,
    monkeypatch,
) -> None:
    sequences, targets = raw_data

    fitted_customer_sets = []

    original_fit = LSTMPreprocessor.fit

    def tracked_fit(self, customer_sequences):
        fitted_customer_sets.append(
            set(customer_sequences)
        )

        return original_fit(
            self,
            customer_sequences,
        )

    monkeypatch.setattr(
        LSTMPreprocessor,
        "fit",
        tracked_fit,
    )

    result = cv.run_lstm_cross_validation(
        sequences,
        targets,
    )

    assert len(fitted_customer_sets) == 10

    for index, fold in enumerate(range(1, 6)):

        evaluation_ids = set(
            result.oof_predictions.loc[
                result.oof_predictions["fold"] == fold,
                "customer_id",
            ]
        )

        inner_ids = fitted_customer_sets[index * 2]
        outer_ids = fitted_customer_sets[index * 2 + 1]

        assert inner_ids < outer_ids
        assert outer_ids.isdisjoint(evaluation_ids)
        assert outer_ids | evaluation_ids == set(targets.index)


def test_oof_reproducibility(
    raw_data,
    fast_config,
) -> None:
    first = cv.run_lstm_cross_validation(*raw_data)
    second = cv.run_lstm_cross_validation(*raw_data)

    pd.testing.assert_frame_equal(
        first.oof_predictions,
        second.oof_predictions,
    )

    assert first.oof_metrics == second.oof_metrics


@pytest.fixture
def oof_data() -> tuple:
    """Create aligned OOF predictions for validation tests."""

    targets = pd.Series(
        [10.0, 20.0, 30.0, 40.0],
        index=[100, 101, 102, 103],
    )

    predictions = pd.DataFrame(
        {
            "customer_id": targets.index,
            "fold": [1, 1, 2, 2],
            "actual": targets.to_numpy(),
            "predicted": [12.0, 18.0, 29.0, 41.0],
            "mean_prediction": [35.0, 35.0, 15.0, 15.0],
            "median_prediction": [35.0, 35.0, 15.0, 15.0],
        }
    )

    return predictions, targets


def test_valid_oof(oof_data) -> None:
    cv.validate_oof_predictions(*oof_data, 2)


def test_missing_oof_column(oof_data) -> None:
    predictions, targets = oof_data

    with pytest.raises(ValueError):
        cv.validate_oof_predictions(
            predictions.drop(columns="predicted"),
            targets,
            2,
        )


def test_missing_oof_customer(oof_data) -> None:
    predictions, targets = oof_data

    with pytest.raises(RuntimeError):
        cv.validate_oof_predictions(
            predictions.iloc[:-1],
            targets,
            2,
        )


def test_duplicate_oof_customer(oof_data) -> None:
    predictions, targets = oof_data

    predictions.loc[1, "customer_id"] = 100

    with pytest.raises(RuntimeError):
        cv.validate_oof_predictions(
            predictions,
            targets,
            2,
        )


def test_invalid_oof_fold(oof_data) -> None:
    predictions, targets = oof_data

    predictions.loc[0, "fold"] = 3

    with pytest.raises(RuntimeError):
        cv.validate_oof_predictions(
            predictions,
            targets,
            2,
        )


def test_oof_target_mismatch(oof_data) -> None:
    predictions, targets = oof_data

    predictions.loc[0, "actual"] = 15.0

    with pytest.raises(AssertionError):
        cv.validate_oof_predictions(
            predictions,
            targets,
            2,
        )


@pytest.mark.parametrize(
    "value",
    [-1, 91, float("nan"), float("inf")],
)
def test_invalid_oof_prediction(oof_data, value) -> None:
    predictions, targets = oof_data

    predictions.loc[0, "predicted"] = value

    with pytest.raises(ValueError):
        cv.validate_oof_predictions(
            predictions,
            targets,
            2,
        )
