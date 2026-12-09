
"""Tests for ANN early stopping and checkpoint restoration."""

import pytest
import torch
from torch import nn

from src.models.ann_early_stopping import (
    EarlyStopping,
    build_early_stopping,
)


@pytest.fixture
def model() -> nn.Module:
    """Create a small model with parameters and buffers."""

    return nn.Sequential(
        nn.Linear(4, 8),
        nn.BatchNorm1d(8),
        nn.ReLU(),
        nn.Linear(8, 1),
    )


@pytest.mark.parametrize(
    "patience",
    [0, -1, True, 1.5, "10", None],
)
def test_invalid_patience(patience) -> None:

    with pytest.raises(ValueError):
        EarlyStopping(patience, 0.0001)


@pytest.mark.parametrize(
    "delta",
    [
        -0.1,
        1.0,
        True,
        float("nan"),
        float("inf"),
        "0.001",
        None,
    ],
)
def test_invalid_delta(delta) -> None:

    with pytest.raises(ValueError):
        EarlyStopping(3, delta)


def test_initial_state() -> None:

    stopper = EarlyStopping(3, 0.001)

    assert stopper.best_score is None
    assert stopper.best_epoch == 0
    assert stopper.counter == 0
    assert not stopper.should_stop


def test_configured_early_stopping() -> None:

    stopper = build_early_stopping()

    assert stopper.patience == 10
    assert stopper.min_delta == 0.0001


def test_first_checkpoint(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    assert not stopper.update(
        0.8, model, 1
    )

    assert stopper.best_score == 0.8
    assert stopper.best_epoch == 1
    assert stopper.counter == 0
    assert stopper.best_state is not None


def test_meaningful_improvement(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    stopper.update(0.8, model, 1)
    stopper.update(0.79, model, 2)

    assert stopper.counter == 1

    stopper.update(0.81, model, 3)

    assert stopper.counter == 0
    assert stopper.best_epoch == 3


def test_small_improvement_preserved(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    stopper.update(0.8, model, 1)
    stopper.update(0.8005, model, 2)

    assert stopper.best_score == 0.8005
    assert stopper.best_epoch == 2
    assert stopper.counter == 1
    assert stopper.reference_score == 0.8


def test_cumulative_improvement(model) -> None:

    stopper = EarlyStopping(4, 0.001)

    stopper.update(0.8, model, 1)
    stopper.update(0.8005, model, 2)
    stopper.update(0.8015, model, 3)

    assert stopper.counter == 0
    assert stopper.best_epoch == 3


def test_equal_score_preserves_first_epoch(
    model,
) -> None:

    stopper = EarlyStopping(3, 0.0)

    stopper.update(0.8, model, 1)
    stopper.update(0.8, model, 2)

    assert stopper.best_epoch == 1
    assert stopper.counter == 1


def test_patience_trigger(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    assert not stopper.update(0.8, model, 1)
    assert not stopper.update(0.79, model, 2)
    assert not stopper.update(0.78, model, 3)

    assert stopper.update(0.77, model, 4)

    assert stopper.should_stop
    assert stopper.counter == 3


def test_update_after_stop(model) -> None:

    stopper = EarlyStopping(1, 0.001)

    stopper.update(0.8, model, 1)
    stopper.update(0.7, model, 2)

    with pytest.raises(RuntimeError):
        stopper.update(0.9, model, 3)


@pytest.mark.parametrize(
    "score",
    [
        -0.1,
        1.1,
        True,
        float("nan"),
        float("inf"),
        "0.8",
        None,
    ],
)
def test_invalid_score(
    model,
    score,
) -> None:

    stopper = EarlyStopping(3, 0.001)

    with pytest.raises(ValueError):
        stopper.update(score, model, 1)


@pytest.mark.parametrize(
    "epoch",
    [0, -1, True, 1.5, 2],
)
def test_invalid_epoch(
    model,
    epoch,
) -> None:

    stopper = EarlyStopping(3, 0.001)

    with pytest.raises(ValueError):
        stopper.update(0.8, model, epoch)


def test_duplicate_epoch(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    stopper.update(0.8, model, 1)

    with pytest.raises(ValueError):
        stopper.update(0.9, model, 1)


def test_checkpoint_independence(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    stopper.update(0.8, model, 1)

    before = {
        name: value.clone()
        for name, value
        in stopper.best_state.items()
    }

    with torch.no_grad():

        for parameter in model.parameters():
            parameter.add_(10)

    assert all(
        torch.equal(
            before[name],
            value,
        )
        for name, value
        in stopper.best_state.items()
    )


def test_restore_parameters_and_buffers(
    model,
) -> None:

    stopper = EarlyStopping(3, 0.001)

    model.eval()

    inputs = torch.ones(8, 4)

    with torch.no_grad():
        expected = model(inputs).clone()

    stopper.update(0.8, model, 1)

    model.train()

    with torch.no_grad():

        model(torch.randn(16, 4))

        for parameter in model.parameters():
            parameter.add_(5)

    stopper.update(0.7, model, 2)

    stopper.restore_best(model)

    assert not model.training

    with torch.no_grad():
        actual = model(inputs)

    assert torch.equal(expected, actual)

    assert all(
        torch.equal(
            value,
            stopper.best_state[name],
        )
        for name, value
        in model.state_dict().items()
    )


def test_restore_without_checkpoint(
    model,
) -> None:

    stopper = EarlyStopping(3, 0.001)

    with pytest.raises(RuntimeError):
        stopper.restore_best(model)


def test_non_finite_checkpoint(model) -> None:

    stopper = EarlyStopping(3, 0.001)

    with torch.no_grad():

        next(
            model.parameters()
        ).fill_(float("nan"))

    with pytest.raises(FloatingPointError):
        stopper.update(0.8, model, 1)

    assert stopper.best_state is None


def test_best_checkpoint_replacement(
    model,
) -> None:

    stopper = EarlyStopping(3, 0.001)

    stopper.update(0.8, model, 1)

    with torch.no_grad():

        for parameter in model.parameters():
            parameter.add_(1)

    expected = {
        name: value.clone()
        for name, value
        in model.state_dict().items()
    }

    stopper.update(0.85, model, 2)

    assert stopper.best_epoch == 2

    assert all(
        torch.equal(
            expected[name],
            value,
        )
        for name, value
        in stopper.best_state.items()
    )
