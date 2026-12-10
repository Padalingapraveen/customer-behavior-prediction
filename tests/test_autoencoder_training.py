"""Tests for autoencoder reconstruction training."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import autoencoder_training as training
from src.models.autoencoder_batching import (
    AutoencoderBatch,
    build_autoencoder_loader,
)
from src.models.autoencoder_model import (
    build_autoencoder,
    configure_autoencoder_runtime,
)
from src.models.autoencoder_preprocessing import AutoencoderPartition


@pytest.fixture(scope="module", autouse=True)
def runtime():
    """Configure deterministic CPU execution."""

    configure_autoencoder_runtime()


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def model():
    torch.manual_seed(42)

    return build_autoencoder(8)


@pytest.fixture
def partition():
    generator = torch.Generator().manual_seed(42)

    return AutoencoderPartition(
        features=torch.randn(
            (65, 8),
            generator=generator,
        ),
        customer_ids=tuple(range(1, 66)),
    )


@pytest.fixture
def validation_partition():
    generator = torch.Generator().manual_seed(43)

    return AutoencoderPartition(
        features=torch.randn(
            (17, 8),
            generator=generator,
        ),
        customer_ids=tuple(range(101, 118)),
    )


@pytest.fixture
def train_loader(partition):
    return build_autoencoder_loader(
        partition,
        training=True,
    )


@pytest.fixture
def validation_loader(validation_partition):
    return build_autoencoder_loader(
        validation_partition,
        training=False,
    )


def test_optimizer_type(model):
    optimizer = training.build_optimizer(model)

    assert isinstance(optimizer, torch.optim.Adam)


def test_optimizer_settings(model):
    optimizer = training.build_optimizer(model)

    assert optimizer.param_groups[0]["lr"] == 0.001

    assert optimizer.param_groups[0]["weight_decay"] == 0.0


def test_no_trainable_parameters(model):
    for parameter in model.parameters():

        parameter.requires_grad_(False)

    with pytest.raises(ValueError):
        training.build_optimizer(model)


@pytest.mark.parametrize(
    "key,value",
    [
        ("optimizer", "sgd"),
        ("learning_rate", 0),
        ("learning_rate", -0.01),
        ("learning_rate", float("nan")),
        ("weight_decay", -1),
        ("weight_decay", float("inf")),
    ],
)
def test_invalid_optimizer_settings(
    model,
    monkeypatch,
    key,
    value,
):
    config = training.load_config()

    config["modeling"]["autoencoder"][key] = value

    monkeypatch.setattr(
        training,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        training.build_optimizer(model)


def test_loss_function():
    criterion = training.build_loss_function()

    assert isinstance(criterion, nn.MSELoss)

    assert criterion.reduction == "mean"


def test_invalid_loss_configuration(monkeypatch):
    config = training.load_config()

    config["modeling"]["autoencoder"]["loss"] = "mae"

    monkeypatch.setattr(
        training,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        training.build_loss_function()


def test_mse_calculation():
    criterion = training.build_loss_function()

    actual = torch.tensor([[1.0, 2.0]])

    reconstructed = torch.tensor([[3.0, 4.0]])

    assert criterion(
        reconstructed,
        actual,
    ).item() == 4.0


def test_valid_loader(train_loader):
    training.validate_loader(train_loader)


def test_invalid_loader():
    loader = DataLoader(
        TensorDataset(torch.zeros((4, 8))),
        batch_size=2,
    )

    with pytest.raises(TypeError):
        training.validate_loader(loader)


def test_valid_batch(train_loader):
    batch = next(iter(train_loader))

    training.validate_batch(batch)


def test_invalid_batch_type():
    with pytest.raises(TypeError):
        training.validate_batch(None)


def test_valid_reconstruction():
    features = torch.zeros((3, 8))

    training.validate_reconstruction(
        features.clone(),
        features,
    )


def test_invalid_reconstruction_type():
    with pytest.raises(TypeError):
        training.validate_reconstruction(
            None,
            torch.zeros((3, 8)),
        )


def test_reconstruction_shape_mismatch():
    with pytest.raises(ValueError):
        training.validate_reconstruction(
            torch.zeros((3, 7)),
            torch.zeros((3, 8)),
        )


def test_reconstruction_dtype():
    with pytest.raises(ValueError):
        training.validate_reconstruction(
            torch.zeros((3, 8), dtype=torch.float64),
            torch.zeros((3, 8)),
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_reconstruction(value):
    reconstructed = torch.full(
        (3, 8),
        value,
    )

    with pytest.raises(FloatingPointError):
        training.validate_reconstruction(
            reconstructed,
            torch.zeros((3, 8)),
        )


@pytest.mark.parametrize("value", [0.0, 0.1, 10.0])
def test_valid_loss(value):
    training.validate_loss(torch.tensor(value))


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_loss(value):
    with pytest.raises(FloatingPointError):
        training.validate_loss(torch.tensor(value))


def test_non_scalar_loss():
    with pytest.raises(FloatingPointError):
        training.validate_loss(
            torch.tensor([1.0, 2.0])
        )


def test_expected_feature_lookup(train_loader):
    expected = training.get_expected_features(
        train_loader.dataset
    )

    assert len(expected) == 65

    assert torch.equal(
        expected[1],
        train_loader.dataset.features[0],
    )


def test_register_batch(train_loader):
    expected = training.get_expected_features(
        train_loader.dataset
    )

    seen = set()

    batch = next(iter(train_loader))

    training.register_batch(
        batch,
        expected,
        seen,
    )

    assert seen == set(batch.customer_ids)


def test_duplicate_batch(train_loader):
    expected = training.get_expected_features(
        train_loader.dataset
    )

    batch = next(iter(train_loader))

    seen = set(batch.customer_ids)

    with pytest.raises(RuntimeError):
        training.register_batch(
            batch,
            expected,
            seen,
        )


def test_unknown_customer(train_loader):
    expected = training.get_expected_features(
        train_loader.dataset
    )

    batch = AutoencoderBatch(
        features=torch.zeros((1, 8)),
        customer_ids=(99999,),
    )

    with pytest.raises(RuntimeError):
        training.register_batch(
            batch,
            expected,
            set(),
        )


def test_feature_alignment_mismatch(train_loader):
    expected = training.get_expected_features(
        train_loader.dataset
    )

    batch = next(iter(train_loader))

    batch.features = batch.features + 1

    with pytest.raises(RuntimeError):
        training.register_batch(
            batch,
            expected,
            set(),
        )


def test_complete_coverage():
    training.validate_customer_coverage(
        {1, 2, 3},
        {1, 2, 3},
    )


def test_incomplete_coverage():
    with pytest.raises(RuntimeError):
        training.validate_customer_coverage(
            {1, 2},
            {1, 2, 3},
        )


def test_reconstruction_errors():
    features = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]]
    )

    reconstructed = torch.tensor(
        [[2.0, 4.0], [3.0, 4.0]]
    )

    errors, feature_errors = (
        training.calculate_reconstruction_errors(
            features,
            reconstructed,
        )
    )

    np.testing.assert_allclose(
        errors,
        [2.5, 0.0],
    )

    np.testing.assert_allclose(
        feature_errors,
        [[1.0, 4.0], [0.0, 0.0]],
    )


def test_reconstruction_error_dtype():
    features = torch.zeros((2, 8))

    errors, feature_errors = (
        training.calculate_reconstruction_errors(
            features,
            features,
        )
    )

    assert errors.dtype == np.float64

    assert feature_errors.dtype == np.float64


def test_perfect_reconstruction():
    features = torch.randn((5, 8))

    errors, feature_errors = (
        training.calculate_reconstruction_errors(
            features,
            features,
        )
    )

    assert np.all(errors == 0)

    assert np.all(feature_errors == 0)


def test_large_reconstruction_errors():
    features = torch.full((2, 8), 1e20)

    reconstructed = -features

    errors, _ = training.calculate_reconstruction_errors(
        features,
        reconstructed,
    )

    assert np.isfinite(errors).all()


def test_empty_reconstruction():
    features = torch.zeros((0, 8))

    with pytest.raises(ValueError):
        training.calculate_reconstruction_errors(
            features,
            features,
        )


def test_non_finite_original_features():
    features = torch.full(
        (2, 8),
        float("nan"),
    )

    with pytest.raises(ValueError):
        training.calculate_reconstruction_errors(
            features,
            torch.zeros((2, 8)),
        )


def test_error_summary():
    metrics = training.summarize_reconstruction_errors(
        np.array([0.0, 1.0, 2.0])
    )

    assert metrics["mean_error"] == 1.0

    assert metrics["median_error"] == 1.0

    assert metrics["min_error"] == 0.0

    assert metrics["max_error"] == 2.0

    assert metrics["std_error"] == pytest.approx(
        np.sqrt(2 / 3)
    )


@pytest.mark.parametrize(
    "errors",
    [
        [],
        [[1, 2]],
        [-1, 2],
        [float("nan")],
        [float("inf")],
    ],
)
def test_invalid_error_summary(errors):
    with pytest.raises(ValueError):
        training.summarize_reconstruction_errors(
            np.asarray(errors)
        )


def test_train_one_epoch(
    model,
    train_loader,
    device,
):
    loss = training.train_one_epoch(
        model,
        train_loader,
        training.build_optimizer(model),
        training.build_loss_function(),
        device,
    )

    assert np.isfinite(loss)

    assert loss >= 0

    assert model.training


def test_training_updates_parameters(
    model,
    train_loader,
    device,
):
    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    training.train_one_epoch(
        model,
        train_loader,
        training.build_optimizer(model),
        training.build_loss_function(),
        device,
    )

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
        )
    )


def test_evaluation_shapes(
    model,
    validation_loader,
    device,
):
    result = training.evaluate_autoencoder(
        model,
        validation_loader,
        training.build_loss_function(),
        device,
    )

    assert result.reconstruction_errors.shape == (17,)

    assert result.feature_errors.shape == (17, 8)

    assert len(result.customer_ids) == 17

    assert np.isfinite(result.loss)

    assert not model.training


def test_evaluation_customer_order(
    model,
    validation_loader,
    device,
):
    result = training.evaluate_autoencoder(
        model,
        validation_loader,
        training.build_loss_function(),
        device,
    )

    assert (
        result.customer_ids
        == validation_loader.dataset.customer_ids
    )


def test_evaluation_preserves_parameters(
    model,
    validation_loader,
    device,
):
    before = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    training.evaluate_autoencoder(
        model,
        validation_loader,
        training.build_loss_function(),
        device,
    )

    for name, value in model.state_dict().items():

        assert torch.equal(
            value,
            before[name],
        )


def test_evaluation_no_gradients(
    model,
    validation_loader,
    device,
):
    training.evaluate_autoencoder(
        model,
        validation_loader,
        training.build_loss_function(),
        device,
    )

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_error_consistency(
    model,
    validation_loader,
    device,
):
    result = training.evaluate_autoencoder(
        model,
        validation_loader,
        training.build_loss_function(),
        device,
    )

    np.testing.assert_allclose(
        result.reconstruction_errors,
        result.feature_errors.mean(axis=1),
    )

    assert result.loss == pytest.approx(
        result.reconstruction_errors.mean(),
        rel=1e-5,
    )


def test_weighted_validation_loss(device):
    class ZeroModel(nn.Module):

        def forward(self, features):
            return torch.zeros_like(features)

    features = torch.ones((65, 8))

    features[-1] = 10.0

    partition = AutoencoderPartition(
        features=features,
        customer_ids=tuple(range(1, 66)),
    )

    loader = build_autoencoder_loader(
        partition,
        training=False,
    )

    result = training.evaluate_autoencoder(
        ZeroModel(),
        loader,
        training.build_loss_function(),
        device,
    )

    expected = (64 * 1.0 + 100.0) / 65

    assert result.loss == pytest.approx(expected)


def test_evaluation_reproducibility(
    model,
    validation_loader,
    device,
):
    criterion = training.build_loss_function()

    first = training.evaluate_autoencoder(
        model,
        validation_loader,
        criterion,
        device,
    )

    second = training.evaluate_autoencoder(
        model,
        validation_loader,
        criterion,
        device,
    )

    np.testing.assert_array_equal(
        first.reconstruction_errors,
        second.reconstruction_errors,
    )


def test_synthetic_learning(
    model,
    train_loader,
    device,
):
    criterion = training.build_loss_function()

    optimizer = training.build_optimizer(model)

    initial = training.evaluate_autoencoder(
        model,
        train_loader,
        criterion,
        device,
    ).loss

    for _ in range(20):

        training.train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

    final = training.evaluate_autoencoder(
        model,
        train_loader,
        criterion,
        device,
    ).loss

    assert final < initial


def test_training_epoch(
    model,
    train_loader,
    validation_loader,
    device,
):
    result = training.run_training_epoch(
        model,
        train_loader,
        validation_loader,
        training.build_optimizer(model),
        training.build_loss_function(),
        device,
        epoch=1,
    )

    assert result.epoch == 1

    assert result.training_loss >= 0

    assert result.validation_loss >= 0

    assert "mean_error" in result.metrics


@pytest.mark.parametrize(
    "epoch",
    [0, -1, True, 1.5, "1"],
)
def test_invalid_epoch(
    model,
    train_loader,
    validation_loader,
    device,
    epoch,
):
    with pytest.raises(ValueError):
        training.run_training_epoch(
            model,
            train_loader,
            validation_loader,
            training.build_optimizer(model),
            training.build_loss_function(),
            device,
            epoch=epoch,
        )


def test_overlapping_partitions(
    model,
    train_loader,
    device,
):
    with pytest.raises(ValueError):
        training.run_training_epoch(
            model,
            train_loader,
            train_loader,
            training.build_optimizer(model),
            training.build_loss_function(),
            device,
            epoch=1,
        )


def test_epoch_record():
    result = training.AutoencoderEpochResult(
        epoch=1,
        training_loss=0.8,
        validation_loss=0.9,
        metrics={"mean_error": 0.9},
    )

    record = training.epoch_to_record(result)

    assert record == {
        "epoch": 1,
        "training_loss": 0.8,
        "validation_loss": 0.9,
        "mean_error": 0.9,
    }


def test_non_finite_training_loss(
    model,
    train_loader,
    device,
):
    class InvalidLoss(nn.Module):

        def forward(self, predictions, targets):
            return torch.tensor(float("nan"))

    with pytest.raises(FloatingPointError):
        training.train_one_epoch(
            model,
            train_loader,
            training.build_optimizer(model),
            InvalidLoss(),
            device,
        )


def test_non_finite_validation_loss(
    model,
    validation_loader,
    device,
):
    class InvalidLoss(nn.Module):

        def forward(self, predictions, targets):
            return torch.tensor(float("inf"))

    with pytest.raises(FloatingPointError):
        training.evaluate_autoencoder(
            model,
            validation_loader,
            InvalidLoss(),
            device,
        )


def test_non_finite_parameters(
    model,
    train_loader,
    device,
):
    with torch.no_grad():

        next(model.parameters()).fill_(
            float("nan")
        )

    with pytest.raises(FloatingPointError):
        training.train_one_epoch(
            model,
            train_loader,
            training.build_optimizer(model),
            training.build_loss_function(),
            device,
        )


def test_training_does_not_modify_features(
    model,
    train_loader,
    device,
):
    before = train_loader.dataset.features.clone()

    training.train_one_epoch(
        model,
        train_loader,
        training.build_optimizer(model),
        training.build_loss_function(),
        device,
    )

    assert torch.equal(
        before,
        train_loader.dataset.features,
    )