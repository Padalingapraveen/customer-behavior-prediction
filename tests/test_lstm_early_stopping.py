
"""Tests for LSTM early stopping and checkpoint restoration."""

import pytest
import torch
from torch import nn

from src.models.lstm_early_stopping import (
    LSTMEarlyStopping,
    build_early_stopping,
)


@pytest.fixture
def model() -> nn.Module:
    """Create a small checkpoint-compatible model."""

    return nn.Linear(3, 1)


def test_configured_controller() -> None:
    controller = build_early_stopping()

    assert controller.patience == 10
    assert controller.min_delta == pytest.approx(0.0001)
    assert controller.last_epoch == 0
    assert controller.best_score is None


@pytest.mark.parametrize(
    "patience",
    [0, -1, True, 1.5, "10"],
)
def test_invalid_patience(patience) -> None:
    with pytest.raises(ValueError):
        LSTMEarlyStopping(patience, 0.01)


@pytest.mark.parametrize(
    "delta",
    [-1, True, float("nan"), float("inf"), "0.1"],
)
def test_invalid_delta(delta) -> None:
    with pytest.raises(ValueError):
        LSTMEarlyStopping(3, delta)


@pytest.mark.parametrize(
    "score",
    [-1, True, float("nan"), float("inf"), "20"],
)
def test_invalid_score(model, score) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    with pytest.raises(ValueError):
        controller.update(score, model, 1)


@pytest.mark.parametrize("epoch", [0, -1, 2, True, 1.5])
def test_invalid_epoch(model, epoch) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    with pytest.raises(ValueError):
        controller.update(20.0, model, epoch)


def test_first_checkpoint(model) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    assert not controller.update(20.0, model, 1)

    assert controller.best_score == 20.0
    assert controller.best_epoch == 1
    assert controller.counter == 0
    assert controller.best_state is not None


def test_meaningful_improvement(model) -> None:
    controller = LSTMEarlyStopping(3, 0.1)

    controller.update(20.0, model, 1)
    controller.update(20.2, model, 2)

    assert controller.counter == 1

    controller.update(19.5, model, 3)

    assert controller.counter == 0
    assert controller.best_epoch == 3


def test_small_improvement_preserved(model) -> None:
    controller = LSTMEarlyStopping(3, 0.1)

    controller.update(20.0, model, 1)
    controller.update(19.95, model, 2)

    assert controller.best_score == 19.95
    assert controller.best_epoch == 2
    assert controller.counter == 1
    assert controller.reference_score == 20.0


def test_cumulative_improvement(model) -> None:
    controller = LSTMEarlyStopping(4, 0.1)

    controller.update(20.0, model, 1)
    controller.update(19.95, model, 2)
    controller.update(19.89, model, 3)

    assert controller.counter == 0
    assert controller.reference_score == 19.89


def test_equal_score(model) -> None:
    controller = LSTMEarlyStopping(3, 0.0)

    controller.update(20.0, model, 1)
    controller.update(20.0, model, 2)

    assert controller.best_epoch == 1
    assert controller.counter == 1


def test_patience_trigger(model) -> None:
    controller = LSTMEarlyStopping(2, 0.01)

    assert not controller.update(20.0, model, 1)
    assert not controller.update(21.0, model, 2)
    assert controller.update(22.0, model, 3)

    assert controller.should_stop
    assert controller.best_epoch == 1


def test_update_after_stopping(model) -> None:
    controller = LSTMEarlyStopping(1, 0.01)

    controller.update(20.0, model, 1)
    controller.update(21.0, model, 2)

    with pytest.raises(RuntimeError):
        controller.update(19.0, model, 3)


def test_restore_without_checkpoint(model) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    with pytest.raises(RuntimeError):
        controller.restore_best(model)


def test_checkpoint_is_independent(model) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    original = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    controller.update(20.0, model, 1)

    with torch.no_grad():
        model.weight.add_(10)

    for name, value in original.items():
        assert torch.equal(
            value,
            controller.best_state[name],
        )


def test_restore_best_parameters(model) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    controller.update(20.0, model, 1)

    with torch.no_grad():
        model.weight.add_(2)

    controller.update(19.0, model, 2)

    best = model.weight.detach().clone()

    with torch.no_grad():
        model.weight.add_(5)

    controller.update(21.0, model, 3)

    controller.restore_best(model)

    assert torch.equal(model.weight, best)
    assert not model.training


def test_nonfinite_checkpoint(model) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    with torch.no_grad():
        model.weight.fill_(float("nan"))

    with pytest.raises(FloatingPointError):
        controller.update(20.0, model, 1)


def test_empty_checkpoint() -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    with pytest.raises(ValueError):
        controller.update(20.0, nn.Identity(), 1)


def test_zero_mae(model) -> None:
    controller = LSTMEarlyStopping(3, 0.01)

    controller.update(0.0, model, 1)

    assert controller.best_score == 0.0
