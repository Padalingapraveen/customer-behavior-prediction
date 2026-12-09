
"""Tests for multi-epoch LSTM training and restoration."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.lstm_batching import build_lstm_loader
from src.models.lstm_dataset import LSTMDataset
from src.models.lstm_early_stopping import LSTMEarlyStopping
from src.models.lstm_model import (
    build_lstm,
    configure_lstm_runtime,
)
from src.models.lstm_preprocessing import LSTMPreprocessor
from src.models.lstm_trainer import (
    fit_lstm,
    validate_max_epochs,
)
from src.models.lstm_training import (
    build_loss_function,
    evaluate_lstm,
)


def make_dataset(
    start: int,
    count: int,
) -> LSTMDataset:
    """Create deterministic synthetic customer sequences."""

    rng = np.random.default_rng(42 + start)

    input_dim = LSTMPreprocessor().input_dim

    sequences = {
        customer_id: rng.normal(
            size=(customer_id % 5 + 1, input_dim)
        ).astype(np.float32)
        for customer_id in range(start, start + count)
    }

    targets = pd.Series(
        {
            customer_id: float(customer_id % 60 + 1)
            for customer_id in sequences
        }
    )

    return LSTMDataset(sequences, targets)


@pytest.fixture
def training_components() -> tuple:
    """Create fresh model and isolated customer loaders."""

    device = configure_lstm_runtime(42)

    train = make_dataset(100, 16)
    validation = make_dataset(200, 8)

    model = build_lstm(train.input_dim)

    train_loader = build_lstm_loader(
        train,
        training=True,
        seed=42,
    )

    validation_loader = build_lstm_loader(
        validation,
        training=False,
        seed=42,
    )

    return model, train_loader, validation_loader, device


@pytest.mark.parametrize(
    "epochs",
    [0, -1, True, 1.5, "3"],
)
def test_invalid_max_epochs(epochs) -> None:
    with pytest.raises(ValueError):
        validate_max_epochs(epochs)


def test_valid_max_epochs() -> None:
    validate_max_epochs(3)


def test_complete_training(training_components) -> None:
    result = fit_lstm(
        *training_components,
        max_epochs=3,
    )

    assert result.epochs_completed == 3
    assert len(result.history) == 3
    assert result.best_epoch in (1, 2, 3)
    assert not result.stopped_early
    assert not result.model.training
    assert result.training_seconds >= 0


def test_history_columns(training_components) -> None:
    result = fit_lstm(
        *training_components,
        max_epochs=2,
    )

    expected = {
        "epoch",
        "training_loss",
        "validation_loss",
        "mae",
        "rmse",
        "r2",
        "best_mae",
        "best_epoch",
        "patience_counter",
        "is_best_epoch",
    }

    assert set(result.history.columns) == expected
    assert result.history["epoch"].tolist() == [1, 2]


def test_best_mae_restored(training_components) -> None:
    result = fit_lstm(
        *training_components,
        max_epochs=4,
    )

    assert result.best_score == pytest.approx(
        result.history["mae"].min()
    )

    assert result.validation.metrics["mae"] == pytest.approx(
        result.best_score
    )


def test_restored_metrics(training_components) -> None:
    result = fit_lstm(
        *training_components,
        max_epochs=3,
    )

    best = result.history.loc[
        result.history["epoch"] == result.best_epoch
    ].iloc[0]

    for metric in ("mae", "rmse", "r2"):
        assert result.validation.metrics[
            metric
        ] == pytest.approx(best[metric])

    assert result.validation.loss == pytest.approx(
        best["validation_loss"]
    )


def test_early_stopping_trigger(training_components) -> None:
    controller = LSTMEarlyStopping(
        patience=2,
        min_delta=100.0,
    )

    result = fit_lstm(
        *training_components,
        max_epochs=10,
        early_stopping=controller,
    )

    assert result.stopped_early
    assert result.epochs_completed == 3


def test_reused_controller(training_components) -> None:
    model = training_components[0]

    controller = LSTMEarlyStopping(3, 0.01)

    controller.update(20.0, model, 1)

    with pytest.raises(ValueError):
        fit_lstm(
            *training_components,
            max_epochs=2,
            early_stopping=controller,
        )


def test_overlapping_customers(training_components) -> None:
    model, train_loader, _, device = training_components

    with pytest.raises(ValueError):
        fit_lstm(
            model,
            train_loader,
            train_loader,
            device,
            max_epochs=2,
        )


def test_single_validation_customer(
    training_components,
) -> None:
    model, train_loader, _, device = training_components

    validation = build_lstm_loader(
        make_dataset(500, 1),
        training=False,
    )

    with pytest.raises(ValueError):
        fit_lstm(
            model,
            train_loader,
            validation,
            device,
            max_epochs=2,
        )


def test_parameters_updated(training_components) -> None:
    model = training_components[0]

    before = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    result = fit_lstm(
        *training_components,
        max_epochs=2,
    )

    assert any(
        not torch.equal(before[name], value)
        for name, value in result.model.state_dict().items()
    )


def test_restored_prediction_reproduction(
    training_components,
) -> None:
    _, _, validation_loader, device = training_components

    result = fit_lstm(
        *training_components,
        max_epochs=3,
    )

    repeated = evaluate_lstm(
        result.model,
        validation_loader,
        build_loss_function(),
        device,
    )

    np.testing.assert_array_equal(
        repeated.predictions,
        result.validation.predictions,
    )

    assert repeated.metrics == result.validation.metrics


def test_deterministic_training() -> None:
    results = []

    for _ in range(2):

        device = configure_lstm_runtime(42)

        train = make_dataset(100, 16)
        validation = make_dataset(200, 8)

        result = fit_lstm(
            build_lstm(train.input_dim),
            build_lstm_loader(train, True, 42),
            build_lstm_loader(validation, False, 42),
            device,
            max_epochs=3,
        )

        results.append(result)

    pd.testing.assert_frame_equal(
        results[0].history,
        results[1].history,
    )

    np.testing.assert_array_equal(
        results[0].validation.predictions,
        results[1].validation.predictions,
    )
