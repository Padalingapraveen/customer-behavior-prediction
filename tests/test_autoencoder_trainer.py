"""Tests for multi-epoch autoencoder training."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.models import autoencoder_trainer as trainer
from src.models.autoencoder_batching import (
    build_autoencoder_loader,
)
from src.models.autoencoder_early_stopping import (
    AutoencoderEarlyStopping,
)
from src.models.autoencoder_model import (
    build_autoencoder,
    configure_autoencoder_runtime,
)
from src.models.autoencoder_preprocessing import (
    AutoencoderPartition,
)
from src.models.autoencoder_trainer import (
    AutoencoderTrainingResult,
    fit_autoencoder,
    validate_max_epochs,
)
from src.models.autoencoder_training import (
    build_loss_function,
    evaluate_autoencoder,
)


def make_partition(
    start: int,
    count: int,
    seed: int,
) -> AutoencoderPartition:
    """Create reproducible synthetic customer features."""

    generator = torch.Generator().manual_seed(seed)

    return AutoencoderPartition(
        features=torch.randn(
            (count, 8),
            generator=generator,
        ),
        customer_ids=tuple(
            range(start, start + count)
        ),
    )


@pytest.fixture
def training_components():
    device = configure_autoencoder_runtime(42)

    train = make_partition(1, 65, 42)
    validation = make_partition(101, 17, 43)

    model = build_autoencoder(8)

    train_loader = build_autoencoder_loader(
        train,
        training=True,
        seed=42,
    )

    validation_loader = build_autoencoder_loader(
        validation,
        training=False,
        seed=42,
    )

    return (
        model,
        train_loader,
        validation_loader,
        device,
    )


@pytest.mark.parametrize(
    "epochs",
    [0, -1, True, 1.5, "10", None],
)
def test_invalid_max_epochs(epochs):
    with pytest.raises(ValueError):
        validate_max_epochs(epochs)


@pytest.mark.parametrize(
    "epochs",
    [1, 10, 100],
)
def test_valid_max_epochs(epochs):
    validate_max_epochs(epochs)


def test_training_result(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=3,
    )

    assert isinstance(
        result,
        AutoencoderTrainingResult,
    )

    assert result.epochs_completed == 3
    assert result.training_seconds > 0
    assert not result.model.training


def test_history_columns(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=3,
    )

    assert list(result.history.columns) == [
        "epoch",
        "training_loss",
        "validation_loss",
        "mean_error",
        "median_error",
        "std_error",
        "min_error",
        "max_error",
        "best_validation_loss",
        "best_epoch",
        "patience_counter",
        "is_best_epoch",
    ]


def test_history_epoch_sequence(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=4,
    )

    assert result.history["epoch"].tolist() == [
        1, 2, 3, 4
    ]


def test_history_finite(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=3,
    )

    numeric = result.history.select_dtypes(
        include="number"
    )

    assert np.isfinite(numeric.to_numpy()).all()


def test_best_loss(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=5,
    )

    assert result.best_score == pytest.approx(
        result.history["validation_loss"].min()
    )


def test_best_epoch(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=5,
    )

    expected = result.history.loc[
        result.history["validation_loss"].idxmin(),
        "epoch",
    ]

    assert result.best_epoch == expected


def test_best_loss_monotonic(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=5,
    )

    losses = result.history[
        "best_validation_loss"
    ].to_numpy()

    assert np.all(np.diff(losses) <= 0)


def test_restored_loss(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=4,
    )

    assert result.validation.loss == pytest.approx(
        result.best_score
    )


def test_restored_metrics(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=4,
    )

    best = result.history.loc[
        result.history["epoch"] == result.best_epoch
    ].iloc[0]

    for metric in (
        "mean_error",
        "median_error",
        "std_error",
        "min_error",
        "max_error",
    ):
        assert result.validation.metrics[
            metric
        ] == pytest.approx(best[metric])


def test_early_stopping_trigger(training_components):
    controller = AutoencoderEarlyStopping(
        patience=2,
        min_delta=100.0,
    )

    result = fit_autoencoder(
        *training_components,
        max_epochs=10,
        early_stopping=controller,
    )

    assert result.stopped_early
    assert result.epochs_completed == 3


def test_epoch_limit(training_components):
    result = fit_autoencoder(
        *training_components,
        max_epochs=2,
    )

    assert result.epochs_completed == 2
    assert not result.stopped_early


def test_stop_at_epoch_limit(training_components):
    controller = AutoencoderEarlyStopping(
        patience=1,
        min_delta=100.0,
    )

    result = fit_autoencoder(
        *training_components,
        max_epochs=2,
        early_stopping=controller,
    )

    assert controller.should_stop
    assert result.epochs_completed == 2
    assert not result.stopped_early


def test_reused_controller(training_components):
    model = training_components[0]

    controller = AutoencoderEarlyStopping(3, 0.01)

    controller.update(1.0, model, 1)

    with pytest.raises(ValueError):
        fit_autoencoder(
            *training_components,
            max_epochs=2,
            early_stopping=controller,
        )


def test_invalid_controller(training_components):
    with pytest.raises(TypeError):
        fit_autoencoder(
            *training_components,
            max_epochs=2,
            early_stopping="invalid",
        )


def test_overlapping_customers(training_components):
    model, train_loader, _, device = (
        training_components
    )

    with pytest.raises(ValueError):
        fit_autoencoder(
            model,
            train_loader,
            train_loader,
            device,
            max_epochs=2,
        )


def test_single_validation_customer(
    training_components,
):
    model, train_loader, _, device = (
        training_components
    )

    validation = build_autoencoder_loader(
        make_partition(500, 1, 43),
        training=False,
    )

    result = fit_autoencoder(
        model,
        train_loader,
        validation,
        device,
        max_epochs=2,
    )

    assert result.validation.customer_ids == (500,)
    assert result.validation.reconstruction_errors.shape == (
        1,
    )


def test_parameters_updated(training_components):
    model = training_components[0]

    before = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    result = fit_autoencoder(
        *training_components,
        max_epochs=2,
    )

    assert any(
        not torch.equal(before[name], value)
        for name, value in result.model.state_dict().items()
    )


def test_validation_customer_alignment(
    training_components,
):
    _, _, validation_loader, _ = training_components

    result = fit_autoencoder(
        *training_components,
        max_epochs=2,
    )

    assert (
        result.validation.customer_ids
        == validation_loader.dataset.customer_ids
    )

    assert result.validation.feature_errors.shape == (
        17, 8
    )


def test_reconstruction_error_consistency(
    training_components,
):
    result = fit_autoencoder(
        *training_components,
        max_epochs=3,
    )

    np.testing.assert_allclose(
        result.validation.reconstruction_errors,
        result.validation.feature_errors.mean(axis=1),
    )


def test_restored_error_reproduction(
    training_components,
):
    _, _, validation_loader, device = (
        training_components
    )

    result = fit_autoencoder(
        *training_components,
        max_epochs=3,
    )

    repeated = evaluate_autoencoder(
        result.model,
        validation_loader,
        build_loss_function(),
        device,
    )

    np.testing.assert_array_equal(
        repeated.reconstruction_errors,
        result.validation.reconstruction_errors,
    )

    np.testing.assert_array_equal(
        repeated.feature_errors,
        result.validation.feature_errors,
    )

    assert repeated.metrics == result.validation.metrics


def test_default_max_epochs(
    training_components,
    monkeypatch,
):
    config = trainer.load_config()

    config["modeling"]["autoencoder"][
        "max_epochs"
    ] = 2

    monkeypatch.setattr(
        trainer,
        "load_config",
        lambda: config,
    )

    result = fit_autoencoder(
        *training_components,
    )

    assert result.epochs_completed == 2


def test_invalid_restored_loss(
    training_components,
    monkeypatch,
):
    original = trainer.evaluate_autoencoder

    def invalid_evaluation(*args, **kwargs):
        result = original(*args, **kwargs)
        result.loss += 1.0
        return result

    monkeypatch.setattr(
        trainer,
        "evaluate_autoencoder",
        invalid_evaluation,
    )

    with pytest.raises(
        RuntimeError,
        match="Restored validation loss",
    ):
        fit_autoencoder(
            *training_components,
            max_epochs=2,
        )


def test_invalid_restored_metric(
    training_components,
    monkeypatch,
):
    original = trainer.evaluate_autoencoder

    def invalid_evaluation(*args, **kwargs):
        result = original(*args, **kwargs)
        result.metrics["median_error"] += 1.0
        return result

    monkeypatch.setattr(
        trainer,
        "evaluate_autoencoder",
        invalid_evaluation,
    )

    with pytest.raises(
        RuntimeError,
        match="Restored median_error",
    ):
        fit_autoencoder(
            *training_components,
            max_epochs=2,
        )


def test_deterministic_training():
    results = []

    for _ in range(2):

        device = configure_autoencoder_runtime(42)

        train = make_partition(1, 65, 42)
        validation = make_partition(101, 17, 43)

        result = fit_autoencoder(
            build_autoencoder(8),
            build_autoencoder_loader(
                train,
                training=True,
                seed=42,
            ),
            build_autoencoder_loader(
                validation,
                training=False,
                seed=42,
            ),
            device,
            max_epochs=3,
        )

        results.append(result)

    pd.testing.assert_frame_equal(
        results[0].history,
        results[1].history,
    )

    np.testing.assert_array_equal(
        results[0].validation.reconstruction_errors,
        results[1].validation.reconstruction_errors,
    )

    for name, value in (
        results[0].model.state_dict().items()
    ):
        assert torch.equal(
            value,
            results[1].model.state_dict()[name],
        )