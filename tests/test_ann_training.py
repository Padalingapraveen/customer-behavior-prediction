
"""Tests for ANN training and validation execution."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.ann_batching import (
    build_training_loader,
    build_validation_loader,
)
from src.models.ann_dataset import ANNPartition
from src.models.ann_model import build_ann
from src.models.ann_training import (
    build_loss_function,
    build_optimizer,
    calculate_average_loss,
    epoch_to_record,
    evaluate_ann,
    run_training_epoch,
    train_one_epoch,
    validate_batch,
    validate_gradients,
    validate_logits,
    validate_optimizer_settings,
    validate_parameters,
)
from src.utils.reproducibility import (
    configure_ann_runtime,
)


@pytest.fixture
def device() -> torch.device:
    """Configure a reproducible CPU test environment."""

    return configure_ann_runtime(seed=42)


def make_partition(
    size: int = 128,
    input_dim: int = 5,
) -> ANNPartition:
    """Create synthetic customers with a learnable churn signal."""

    generator = torch.Generator().manual_seed(42)

    features = torch.randn(
        size,
        input_dim,
        generator=generator,
    )

    labels = (
        torch.arange(size) % 2
    ).float()

    features[:, 0] = (
        labels * 4 - 2
    )

    return ANNPartition(
        features=features,
        labels=labels,
        customer_ids=tuple(range(size)),
    )


@pytest.mark.parametrize(
    "learning_rate,weight_decay",
    [
        (0.001, 0.0),
        (0.01, 0.001),
        (1, 0),
    ],
)
def test_valid_optimizer_settings(
    learning_rate,
    weight_decay,
) -> None:

    validate_optimizer_settings(
        learning_rate,
        weight_decay,
    )


@pytest.mark.parametrize(
    "learning_rate",
    [
        0,
        -1,
        True,
        float("nan"),
        float("inf"),
        "0.001",
    ],
)
def test_invalid_learning_rate(
    learning_rate,
) -> None:

    with pytest.raises(ValueError):
        validate_optimizer_settings(
            learning_rate,
            0.0,
        )


@pytest.mark.parametrize(
    "weight_decay",
    [
        -1,
        True,
        float("nan"),
        float("inf"),
        "0.001",
    ],
)
def test_invalid_weight_decay(
    weight_decay,
) -> None:

    with pytest.raises(ValueError):
        validate_optimizer_settings(
            0.001,
            weight_decay,
        )


def test_optimizer_creation() -> None:

    model = build_ann(5)

    optimizer = build_optimizer(model)

    assert isinstance(
        optimizer,
        torch.optim.Adam,
    )

    assert optimizer.param_groups[0]["lr"] > 0


def test_optimizer_without_parameters() -> None:

    with pytest.raises(
        ValueError,
        match="no trainable parameters",
    ):
        build_optimizer(nn.Identity())


def test_loss_function() -> None:

    criterion = build_loss_function()

    assert isinstance(
        criterion,
        nn.BCEWithLogitsLoss,
    )

    assert criterion.reduction == "mean"


def test_valid_batch() -> None:

    validate_batch(
        torch.ones(8, 5),
        torch.zeros(8),
    )


@pytest.mark.parametrize(
    "features,labels",
    [
        (torch.ones(8), torch.zeros(8)),
        (torch.ones(8, 5), torch.zeros(8, 1)),
        (torch.ones(8, 5), torch.zeros(7)),
        (torch.empty(0, 5), torch.empty(0)),
        (torch.empty(8, 0), torch.zeros(8)),
        (torch.ones(8, 5).double(), torch.zeros(8)),
        (torch.ones(8, 5), torch.zeros(8).long()),
        (
            torch.full((8, 5), float("nan")),
            torch.zeros(8),
        ),
        (
            torch.ones(8, 5),
            torch.full((8,), float("inf")),
        ),
        (
            torch.ones(8, 5),
            torch.full((8,), 2.0),
        ),
    ],
)
def test_invalid_batch(
    features,
    labels,
) -> None:

    with pytest.raises(ValueError):
        validate_batch(features, labels)


def test_valid_logits() -> None:

    validate_logits(
        torch.ones(8),
        torch.zeros(8),
    )


def test_invalid_logit_shape() -> None:

    with pytest.raises(
        ValueError,
        match="shapes do not match",
    ):
        validate_logits(
            torch.ones(8, 1),
            torch.zeros(8),
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_non_finite_logits(value) -> None:

    with pytest.raises(FloatingPointError):
        validate_logits(
            torch.full((8,), value),
            torch.zeros(8),
        )


def test_valid_gradients() -> None:

    model = nn.Linear(5, 1)

    model(torch.ones(8, 5)).sum().backward()

    validate_gradients(model)


def test_missing_gradients() -> None:

    model = nn.Linear(5, 1)

    with pytest.raises(
        RuntimeError,
        match="Missing gradient",
    ):
        validate_gradients(model)


def test_frozen_parameters() -> None:

    model = nn.Linear(5, 1)

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    validate_gradients(model)


def test_non_finite_gradients() -> None:

    model = nn.Linear(5, 1)

    model.weight.grad = torch.full_like(
        model.weight,
        float("nan"),
    )

    with pytest.raises(
        FloatingPointError,
        match="Non-finite gradient",
    ):
        validate_gradients(model)


def test_valid_parameters() -> None:

    validate_parameters(
        nn.Linear(5, 1)
    )


def test_non_finite_parameters() -> None:

    model = nn.Linear(5, 1)

    with torch.no_grad():
        model.weight.fill_(float("inf"))

    with pytest.raises(FloatingPointError):
        validate_parameters(model)


def test_weighted_average_loss() -> None:

    result = calculate_average_loss(
        total_loss=0.5 * 64 + 0.9 * 8,
        total_samples=72,
        expected_samples=72,
    )

    assert result == pytest.approx(
        39.2 / 72
    )


def test_empty_loss() -> None:

    with pytest.raises(ValueError):
        calculate_average_loss(
            0.0,
            0,
            0,
        )


def test_incomplete_customer_coverage() -> None:

    with pytest.raises(
        RuntimeError,
        match="coverage mismatch",
    ):
        calculate_average_loss(
            10.0,
            20,
            21,
        )


@pytest.mark.parametrize(
    "loss",
    [
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_average_loss(loss) -> None:

    with pytest.raises(FloatingPointError):
        calculate_average_loss(
            loss,
            10,
            10,
        )


def test_training_updates_parameters(
    device,
) -> None:

    partition = make_partition()

    loader, _ = build_training_loader(
        partition
    )

    model = build_ann(5).to(device)

    before = [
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
    assert model.training

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
        )
    )


def test_validation_preserves_model_state(
    device,
) -> None:

    partition = make_partition()

    loader = build_validation_loader(
        partition
    )

    model = build_ann(5).to(device)

    before = {
        name: value.detach().clone()
        for name, value
        in model.state_dict().items()
    }

    evaluate_ann(
        model,
        loader,
        build_loss_function(),
        device,
    )

    assert not model.training

    assert all(
        torch.equal(
            before[name],
            value,
        )
        for name, value
        in model.state_dict().items()
    )

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_validation_probabilities(
    device,
) -> None:

    partition = make_partition(129)

    loader = build_validation_loader(
        partition
    )

    result = evaluate_ann(
        build_ann(5).to(device),
        loader,
        build_loss_function(),
        device,
    )

    assert result.probabilities.shape == (129,)

    assert np.isfinite(
        result.probabilities
    ).all()

    assert (
        (result.probabilities >= 0)
        & (result.probabilities <= 1)
    ).all()

    np.testing.assert_array_equal(
        result.labels,
        partition.labels.numpy(),
    )


def test_validation_metrics(device) -> None:

    partition = make_partition()

    result = evaluate_ann(
        build_ann(5).to(device),
        build_validation_loader(partition),
        build_loss_function(),
        device,
    )

    for metric in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ):
        assert 0 <= result.metrics[metric] <= 1

    assert sum(
        result.metrics[name]
        for name in (
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        )
    ) == len(partition)


def test_deterministic_validation(device) -> None:

    partition = make_partition()

    loader = build_validation_loader(
        partition
    )

    model = build_ann(5).to(device)

    criterion = build_loss_function()

    first = evaluate_ann(
        model,
        loader,
        criterion,
        device,
    )

    second = evaluate_ann(
        model,
        loader,
        criterion,
        device,
    )

    assert first.loss == second.loss

    np.testing.assert_array_equal(
        first.probabilities,
        second.probabilities,
    )

    assert first.metrics == second.metrics


def test_singleton_training_batch(device) -> None:

    dataset = TensorDataset(
        torch.ones(1, 5),
        torch.zeros(1),
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
    )

    model = build_ann(5).to(device)

    with pytest.raises(
        ValueError,
        match="at least two",
    ):
        train_one_epoch(
            model,
            loader,
            build_optimizer(model),
            build_loss_function(),
            device,
        )


def test_dropped_customer_detection(
    device,
) -> None:

    partition = make_partition(129)

    loader = DataLoader(
        TensorDataset(
            partition.features,
            partition.labels,
        ),
        batch_size=64,
        drop_last=True,
    )

    with pytest.raises(
        RuntimeError,
        match="coverage mismatch",
    ):
        evaluate_ann(
            build_ann(5).to(device),
            loader,
            build_loss_function(),
            device,
        )


def test_empty_validation_loader(
    device,
) -> None:

    loader = DataLoader(
        TensorDataset(
            torch.empty(0, 5),
            torch.empty(0),
        ),
        batch_size=64,
    )

    with pytest.raises(
        ValueError,
        match="No samples",
    ):
        evaluate_ann(
            build_ann(5).to(device),
            loader,
            build_loss_function(),
            device,
        )


def test_invalid_validation_loss(
    device,
) -> None:

    class InvalidLoss(nn.Module):

        def forward(self, logits, labels):

            return torch.tensor(
                float("nan")
            )

    with pytest.raises(
        FloatingPointError,
        match="Invalid validation loss",
    ):
        evaluate_ann(
            build_ann(5).to(device),
            build_validation_loader(
                make_partition()
            ),
            InvalidLoss(),
            device,
        )


def test_invalid_training_loss(
    device,
) -> None:

    class InvalidLoss(nn.Module):

        def forward(self, logits, labels):

            return torch.tensor(
                float("nan")
            )

    model = build_ann(5).to(device)

    loader, _ = build_training_loader(
        make_partition()
    )

    with pytest.raises(
        FloatingPointError,
        match="Invalid training loss",
    ):
        train_one_epoch(
            model,
            loader,
            build_optimizer(model),
            InvalidLoss(),
            device,
        )


def test_complete_training_epoch(
    device,
) -> None:

    train = make_partition(128)

    validation = make_partition(64)

    validation.customer_ids = tuple(
        range(128, 192)
    )

    train_loader, sampler = (
        build_training_loader(train)
    )

    validation_loader = (
        build_validation_loader(validation)
    )

    model = build_ann(5).to(device)

    result = run_training_epoch(
        model,
        train_loader,
        validation_loader,
        sampler,
        build_optimizer(model),
        build_loss_function(),
        device,
        epoch=1,
    )

    assert result.epoch == 1

    assert np.isfinite(
        result.training_loss
    )

    assert np.isfinite(
        result.validation_loss
    )

    assert sampler.epoch == 0

    record = epoch_to_record(result)

    assert record["epoch"] == 1

    assert record["roc_auc"] == (
        result.metrics["roc_auc"]
    )

    assert record["training_loss"] == (
        result.training_loss
    )


@pytest.mark.parametrize(
    "epoch",
    [0, -1, True, 1.5],
)
def test_invalid_epoch(
    device,
    epoch,
) -> None:

    partition = make_partition()

    loader, sampler = build_training_loader(
        partition
    )

    model = build_ann(5).to(device)

    with pytest.raises(
        ValueError,
        match="positive integer",
    ):
        run_training_epoch(
            model,
            loader,
            build_validation_loader(partition),
            sampler,
            build_optimizer(model),
            build_loss_function(),
            device,
            epoch=epoch,
        )


def test_multiple_training_epochs(
    device,
) -> None:

    partition = make_partition(256)

    loader, sampler = build_training_loader(
        partition
    )

    model = build_ann(5).to(device)

    optimizer = build_optimizer(model)

    criterion = build_loss_function()

    losses = []

    for epoch in range(5):

        sampler.set_epoch(epoch)

        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            criterion,
            device,
        )

        losses.append(loss)

    assert all(
        np.isfinite(loss)
        for loss in losses
    )

    assert losses[-1] < losses[0]
