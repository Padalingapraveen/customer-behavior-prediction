"""Tests for autoencoder early stopping."""

import pytest
import torch
from torch import nn

from src.models import autoencoder_early_stopping as stopping
from src.models.autoencoder_early_stopping import (
    AutoencoderEarlyStopping,
    build_early_stopping,
)


@pytest.fixture
def model():
    return nn.Linear(8, 8)


@pytest.mark.parametrize(
    "patience",
    [0, -1, True, 1.5, "10", None],
)
def test_invalid_patience(patience):
    with pytest.raises(ValueError):
        AutoencoderEarlyStopping(patience, 0.01)


@pytest.mark.parametrize(
    "delta",
    [
        -1,
        True,
        "0.01",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_delta(delta):
    with pytest.raises(ValueError):
        AutoencoderEarlyStopping(3, delta)


def test_initial_state():
    controller = AutoencoderEarlyStopping(3, 0.01)

    assert controller.best_score is None
    assert controller.reference_score is None
    assert controller.best_state is None
    assert controller.best_epoch == 0
    assert controller.last_epoch == 0
    assert controller.counter == 0
    assert not controller.should_stop


def test_first_checkpoint(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    assert not controller.update(1.0, model, 1)

    assert controller.best_score == 1.0
    assert controller.reference_score == 1.0
    assert controller.best_epoch == 1
    assert controller.counter == 0


def test_significant_improvement(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)
    controller.update(1.1, model, 2)
    controller.update(0.8, model, 3)

    assert controller.counter == 0
    assert controller.best_epoch == 3
    assert controller.best_score == 0.8
    assert controller.reference_score == 0.8


def test_small_improvement_preserved(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)
    controller.update(0.995, model, 2)

    assert controller.best_score == 0.995
    assert controller.best_epoch == 2
    assert controller.reference_score == 1.0
    assert controller.counter == 1


def test_cumulative_improvement(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)
    controller.update(0.995, model, 2)
    controller.update(0.98, model, 3)

    assert controller.counter == 0
    assert controller.reference_score == 0.98


def test_equal_loss_preserves_earliest_epoch(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)
    controller.update(1.0, model, 2)

    assert controller.best_epoch == 1
    assert controller.counter == 1


def test_early_stopping_trigger(model):
    controller = AutoencoderEarlyStopping(2, 0.01)

    assert not controller.update(1.0, model, 1)
    assert not controller.update(1.1, model, 2)
    assert controller.update(1.2, model, 3)

    assert controller.should_stop
    assert controller.counter == 2


def test_update_after_stopping(model):
    controller = AutoencoderEarlyStopping(1, 0.01)

    controller.update(1.0, model, 1)
    controller.update(1.1, model, 2)

    with pytest.raises(RuntimeError):
        controller.update(0.5, model, 3)


@pytest.mark.parametrize(
    "score",
    [
        -1,
        True,
        None,
        "1",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_score(model, score):
    controller = AutoencoderEarlyStopping(3, 0.01)

    with pytest.raises(ValueError):
        controller.update(score, model, 1)


@pytest.mark.parametrize(
    "epoch",
    [0, -1, True, 1.5, "1", 2, None],
)
def test_invalid_first_epoch(model, epoch):
    controller = AutoencoderEarlyStopping(3, 0.01)

    with pytest.raises(ValueError):
        controller.update(1.0, model, epoch)


def test_nonconsecutive_epoch(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)

    with pytest.raises(ValueError):
        controller.update(0.9, model, 3)


def test_checkpoint_is_independent(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)

    original = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    with torch.no_grad():
        model.weight.add_(10)

    for name, value in controller.best_state.items():
        assert torch.equal(value, original[name])


def test_restore_best_weights(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)

    with torch.no_grad():
        model.weight.add_(1)

    controller.update(0.5, model, 2)

    expected = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    with torch.no_grad():
        model.weight.add_(10)

    controller.update(0.8, model, 3)

    controller.restore_best(model)

    for name, value in model.state_dict().items():
        assert torch.equal(value, expected[name])

    assert not model.training
    assert controller.best_epoch == 2


def test_restore_without_checkpoint(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    with pytest.raises(RuntimeError):
        controller.restore_best(model)


def test_empty_checkpoint():
    controller = AutoencoderEarlyStopping(3, 0.01)

    with pytest.raises(ValueError):
        controller.update(1.0, nn.Identity(), 1)


def test_nonfinite_checkpoint(model):
    controller = AutoencoderEarlyStopping(3, 0.01)

    with torch.no_grad():
        model.weight.fill_(float("nan"))

    with pytest.raises(FloatingPointError):
        controller.update(1.0, model, 1)


def test_zero_loss(model):
    controller = AutoencoderEarlyStopping(3, 0.0)

    controller.update(0.0, model, 1)

    assert controller.best_score == 0.0


def test_zero_delta(model):
    controller = AutoencoderEarlyStopping(3, 0.0)

    controller.update(1.0, model, 1)
    controller.update(0.999, model, 2)

    assert controller.counter == 0
    assert controller.best_epoch == 2


def test_configured_controller():
    controller = build_early_stopping()

    assert controller.patience == 10
    assert controller.min_delta == 0.0001


@pytest.mark.parametrize(
    "key,value",
    [
        ("monitor", "mae"),
        ("mode", "max"),
    ],
)
def test_invalid_configuration(
    monkeypatch,
    key,
    value,
):
    config = stopping.load_config()

    config["modeling"]["autoencoder"][
        "early_stopping"
    ][key] = value

    monkeypatch.setattr(
        stopping,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        build_early_stopping()