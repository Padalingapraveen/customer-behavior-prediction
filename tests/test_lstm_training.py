"""Tests for the LSTM regression training engine."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.lstm_batching import (
    build_lstm_loader,
    collate_lstm_batch,
)
from src.models.lstm_dataset import LSTMDataset
from src.models.lstm_model import build_lstm
from src.models.lstm_training import (
    build_loss_function,
    build_optimizer,
    epoch_to_record,
    evaluate_lstm,
    get_expected_targets,
    register_customers,
    run_training_epoch,
    train_one_epoch,
    validate_batch,
    validate_batch_alignment,
    validate_customer_coverage,
    validate_loader,
    validate_loss,
    validate_predictions,
)
from src.models.regression_metrics import evaluate_regression


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def model():
    torch.manual_seed(42)

    return build_lstm(11)


def make_dataset(
    start: int,
    count: int,
) -> LSTMDataset:
    """Create deterministic synthetic customer sequences."""

    generator = np.random.default_rng(42)

    sequences = {
        customer: generator.normal(
            size=((customer % 5) + 1, 11)
        ).astype(np.float32)
        for customer in range(
            start,
            start + count,
        )
    }

    targets = pd.Series(
        {
            customer: float(
                (customer % 70) + 1
            )
            for customer in sequences
        }
    )

    return LSTMDataset(
        sequences,
        targets,
    )


@pytest.fixture
def dataset():
    return make_dataset(1, 9)


@pytest.fixture
def loader(dataset):
    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_lstm_batch,
    )


@pytest.fixture
def batch(loader):
    return next(iter(loader))


def test_optimizer_configuration(model):
    optimizer = build_optimizer(model)

    assert isinstance(
        optimizer,
        torch.optim.Adam,
    )

    assert optimizer.param_groups[0]["lr"] == (
        pytest.approx(0.001)
    )

    assert optimizer.param_groups[0][
        "weight_decay"
    ] == 0.0


def test_optimizer_without_parameters():
    with pytest.raises(ValueError):

        build_optimizer(nn.Identity())


def test_loss_configuration():
    criterion = build_loss_function()

    assert isinstance(
        criterion,
        nn.SmoothL1Loss,
    )

    assert criterion.beta == 1.0

    assert criterion.reduction == "mean"


def test_known_smooth_l1_loss():
    criterion = build_loss_function()

    predictions = torch.tensor(
        [10.0, 20.0, 30.0]
    )

    targets = torch.tensor(
        [10.0, 20.5, 32.0]
    )

    result = criterion(
        predictions,
        targets,
    )

    expected = (
        0.0 + 0.125 + 1.5
    ) / 3

    assert result.item() == (
        pytest.approx(expected)
    )


def test_valid_batch(batch):
    validate_batch(batch, 90)


def test_invalid_batch_type():
    with pytest.raises(TypeError):

        validate_batch([], 90)


@pytest.mark.parametrize(
    "value",
    [-1.0, 90.0, float("nan"), float("inf")],
)
def test_invalid_targets(batch, value):
    batch.targets[0] = value

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_invalid_target_shape(batch):
    batch.targets = batch.targets.unsqueeze(1)

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_invalid_feature_shape(batch):
    batch.features = batch.features[:, 0]

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_invalid_feature_dtype(batch):
    batch.features = batch.features.double()

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_invalid_target_dtype(batch):
    batch.targets = batch.targets.double()

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_invalid_length_dtype(batch):
    batch.lengths = batch.lengths.float()

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_invalid_length_value(batch):
    batch.lengths[0] = 0

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_nonfinite_features(batch):
    batch.features[0, 0, 0] = float("inf")

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_duplicate_customer_ids(batch):
    batch.customer_ids = (
        1, 1, 3, 4
    )

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_mismatched_customer_count(batch):
    batch.customer_ids = (1,)

    with pytest.raises(ValueError):

        validate_batch(batch, 90)


def test_valid_predictions(batch):
    validate_predictions(
        batch.targets.clone(),
        batch.targets,
        90,
    )


def test_prediction_shape_mismatch(batch):
    with pytest.raises(ValueError):

        validate_predictions(
            torch.zeros(1),
            batch.targets,
            90,
        )


def test_prediction_dtype(batch):
    with pytest.raises(ValueError):

        validate_predictions(
            batch.targets.double(),
            batch.targets,
            90,
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_nonfinite_predictions(batch, value):
    predictions = batch.targets.clone()

    predictions[0] = value

    with pytest.raises(FloatingPointError):

        validate_predictions(
            predictions,
            batch.targets,
            90,
        )


@pytest.mark.parametrize(
    "value",
    [-1.0, 91.0],
)
def test_out_of_range_predictions(batch, value):
    predictions = batch.targets.clone()

    predictions[0] = value

    with pytest.raises(ValueError):

        validate_predictions(
            predictions,
            batch.targets,
            90,
        )


def test_valid_loss():
    validate_loss(torch.tensor(2.0))


@pytest.mark.parametrize(
    "loss",
    [
        torch.tensor(-1.0),
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor([1.0, 2.0]),
    ],
)
def test_invalid_loss(loss):
    with pytest.raises(FloatingPointError):

        validate_loss(loss)


def test_invalid_loader():
    loader = DataLoader(
        torch.zeros(3, 2)
    )

    with pytest.raises(TypeError):

        validate_loader(loader)


def test_customer_registration(batch):
    expected = set(batch.customer_ids)

    seen = set()

    register_customers(
        batch,
        expected,
        seen,
    )

    assert seen == expected


def test_unknown_customer(batch):
    with pytest.raises(RuntimeError):

        register_customers(
            batch,
            {99},
            set(),
        )


def test_repeated_customer(batch):
    expected = set(batch.customer_ids)

    with pytest.raises(RuntimeError):

        register_customers(
            batch,
            expected,
            {batch.customer_ids[0]},
        )


def test_customer_coverage():
    validate_customer_coverage(
        {1, 2, 3},
        {1, 2, 3},
    )


def test_missing_customer():
    with pytest.raises(RuntimeError):

        validate_customer_coverage(
            {1, 2},
            {1, 2, 3},
        )


def test_target_alignment(batch, dataset):
    expected = get_expected_targets(
        dataset
    )

    validate_batch_alignment(
        batch,
        expected,
    )


def test_target_alignment_mismatch(batch, dataset):
    expected = get_expected_targets(
        dataset
    )

    batch.targets[0] += 1

    with pytest.raises(RuntimeError):

        validate_batch_alignment(
            batch,
            expected,
        )


def test_training_updates_parameters(
    model,
    loader,
    device,
):
    original = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    loss = train_one_epoch(
        model,
        loader,
        build_optimizer(model),
        build_loss_function(),
        device,
    )

    assert np.isfinite(loss)

    assert loss >= 0

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            original,
            model.parameters(),
        )
    )


def test_validation_metrics(
    model,
    loader,
    device,
):
    result = evaluate_lstm(
        model,
        loader,
        build_loss_function(),
        device,
    )

    expected = evaluate_regression(
        result.targets,
        result.predictions,
    )

    assert result.metrics == expected

    assert len(result.predictions) == 9

    assert len(result.customer_ids) == 9


def test_validation_parameter_integrity(
    model,
    loader,
    device,
):
    original = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    evaluate_lstm(
        model,
        loader,
        build_loss_function(),
        device,
    )

    for name, value in model.state_dict().items():

        assert torch.equal(
            value,
            original[name],
        )

    assert not model.training

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_validation_weighted_loss(
    model,
    loader,
    device,
):
    criterion = build_loss_function()

    result = evaluate_lstm(
        model,
        loader,
        criterion,
        device,
    )

    expected = criterion(
        torch.from_numpy(result.predictions),
        torch.from_numpy(result.targets),
    ).item()

    assert result.loss == pytest.approx(
        expected,
        rel=1e-6,
    )


def test_validation_customer_order(
    model,
    loader,
    device,
):
    result = evaluate_lstm(
        model,
        loader,
        build_loss_function(),
        device,
    )

    assert result.customer_ids == (
        loader.dataset.customer_ids
    )

    np.testing.assert_array_equal(
        result.targets,
        loader.dataset.targets.numpy(),
    )


def test_deterministic_validation(
    model,
    loader,
    device,
):
    criterion = build_loss_function()

    first = evaluate_lstm(
        model,
        loader,
        criterion,
        device,
    )

    second = evaluate_lstm(
        model,
        loader,
        criterion,
        device,
    )

    np.testing.assert_array_equal(
        first.predictions,
        second.predictions,
    )

    assert first.metrics == second.metrics


def test_missing_customer_detection(
    model,
    dataset,
    device,
):
    loader = DataLoader(
        dataset,
        batch_size=4,
        drop_last=True,
        collate_fn=collate_lstm_batch,
    )

    with pytest.raises(
        RuntimeError,
        match="coverage mismatch",
    ):

        evaluate_lstm(
            model,
            loader,
            build_loss_function(),
            device,
        )


def test_duplicate_customer_detection(
    model,
    dataset,
    device,
):
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=[0, 0],
        collate_fn=collate_lstm_batch,
    )

    with pytest.raises(
        RuntimeError,
        match="more than once",
    ):

        evaluate_lstm(
            model,
            loader,
            build_loss_function(),
            device,
        )


def test_singleton_training(
    model,
    device,
):
    dataset = make_dataset(1, 1)

    loader = build_lstm_loader(
        dataset,
        training=True,
    )

    loss = train_one_epoch(
        model,
        loader,
        build_optimizer(model),
        build_loss_function(),
        device,
    )

    assert np.isfinite(loss)


def test_constant_validation_targets(
    model,
    dataset,
    device,
):
    dataset.targets.fill_(10.0)

    loader = build_lstm_loader(
        dataset,
        training=False,
    )

    with pytest.raises(
        ValueError,
        match="non-constant actual",
    ):

        evaluate_lstm(
            model,
            loader,
            build_loss_function(),
            device,
        )


def test_complete_epoch(
    model,
    loader,
    device,
):
    validation_loader = build_lstm_loader(
        make_dataset(100, 5),
        training=False,
    )

    result = run_training_epoch(
        model,
        loader,
        validation_loader,
        build_optimizer(model),
        build_loss_function(),
        device,
        epoch=1,
    )

    assert result.epoch == 1

    assert result.training_loss >= 0

    assert result.validation_loss >= 0

    assert set(result.metrics) == {
        "mae", "rmse", "r2"
    }

    record = epoch_to_record(result)

    assert set(record) == {
        "epoch",
        "training_loss",
        "validation_loss",
        "mae",
        "rmse",
        "r2",
    }


@pytest.mark.parametrize(
    "epoch",
    [0, -1, True, 1.5],
)
def test_invalid_epoch(
    model,
    loader,
    device,
    epoch,
):
    with pytest.raises(ValueError):

        run_training_epoch(
            model,
            loader,
            loader,
            build_optimizer(model),
            build_loss_function(),
            device,
            epoch,
        )


def test_overlapping_partitions(
    model,
    loader,
    device,
):
    with pytest.raises(
        ValueError,
        match="overlap",
    ):

        run_training_epoch(
            model,
            loader,
            loader,
            build_optimizer(model),
            build_loss_function(),
            device,
            epoch=1,
        )


def test_reproducible_training(dataset, device):
    states = []
    losses = []

    for _ in range(2):

        torch.manual_seed(42)

        model = build_lstm(11)

        loader = build_lstm_loader(
            dataset,
            training=True,
            seed=42,
        )

        loss = train_one_epoch(
            model,
            loader,
            build_optimizer(model),
            build_loss_function(),
            device,
        )

        losses.append(loss)

        states.append(
            {
                name: value.clone()
                for name, value in model.state_dict().items()
            }
        )

    assert losses[0] == pytest.approx(
        losses[1],
        abs=1e-7,
    )

    for name in states[0]:

        torch.testing.assert_close(
            states[0][name],
            states[1][name],
        )