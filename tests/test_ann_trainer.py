
"""Tests for multi-epoch ANN training."""

import numpy as np
import pytest
import torch

from src.models.ann_batching import (
    build_training_loader,
    build_validation_loader,
)

from src.models.ann_dataset import ANNPartition

from src.models.ann_early_stopping import (
    EarlyStopping,
)

from src.models.ann_model import build_ann

from src.models.ann_trainer import (
    fit_ann,
    validate_max_epochs,
)

from src.models.ann_training import (
    build_loss_function,
    evaluate_ann,
)

from src.utils.reproducibility import (
    configure_ann_runtime,
)


@pytest.fixture
def training_setup():
    """Create independent synthetic training partitions."""

    device = configure_ann_runtime(seed=42)

    generator = torch.Generator().manual_seed(42)

    def make_partition(
        size: int,
        offset: int,
    ) -> ANNPartition:

        features = torch.randn(
            size,
            5,
            generator=generator,
        )

        labels = (
            torch.arange(size) % 2
        ).float()

        features[:, 0] = labels * 4 - 2

        return ANNPartition(
            features=features,
            labels=labels,
            customer_ids=tuple(
                range(offset, offset + size)
            ),
        )

    train = make_partition(128, 0)
    validation = make_partition(64, 128)

    train_loader, sampler = (
        build_training_loader(
            train,
            seed=42,
        )
    )

    validation_loader = (
        build_validation_loader(validation)
    )

    return {
        "model": build_ann(5).to(device),
        "train_loader": train_loader,
        "validation_loader": validation_loader,
        "sampler": sampler,
        "device": device,
    }


@pytest.mark.parametrize(
    "epochs",
    [1, 5, 100],
)
def test_valid_max_epochs(epochs) -> None:

    validate_max_epochs(epochs)


@pytest.mark.parametrize(
    "epochs",
    [0, -1, True, 1.5, "10", None],
)
def test_invalid_max_epochs(epochs) -> None:

    with pytest.raises(ValueError):
        validate_max_epochs(epochs)


def test_complete_training(training_setup) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=3,
        early_stopping=EarlyStopping(
            10, 0.0001
        ),
    )

    assert result.epochs_completed == 3
    assert len(result.history) == 3
    assert not result.stopped_early

    assert result.training_seconds > 0

    assert result.history["epoch"].tolist() == [
        1, 2, 3
    ]


def test_best_score_matches_history(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=5,
    )

    assert result.best_score == (
        result.history["roc_auc"].max()
    )

    expected_epoch = int(
        result.history.loc[
            result.history["roc_auc"].idxmax(),
            "epoch",
        ]
    )

    assert result.best_epoch == expected_epoch


def test_restored_validation_metrics(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=3,
    )

    assert result.validation.metrics[
        "roc_auc"
    ] == pytest.approx(result.best_score)

    record = result.history.loc[
        result.history["epoch"]
        == result.best_epoch
    ].iloc[0]

    assert result.validation.loss == pytest.approx(
        record["validation_loss"]
    )

    assert not result.model.training


def test_history_columns(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=2,
    )

    required = {
        "epoch",
        "training_loss",
        "validation_loss",
        "roc_auc",
        "recall",
        "best_roc_auc",
        "best_epoch",
        "patience_counter",
        "is_best_epoch",
    }

    assert required.issubset(
        result.history.columns
    )

    assert np.isfinite(
        result.history.select_dtypes(
            include="number"
        ).to_numpy()
    ).all()


def test_early_stopping_trigger(
    training_setup,
) -> None:

    # A large delta guarantees that no subsequent
    # ROC-AUC improvement can reset patience once
    # the first score exceeds 0.01.

    result = fit_ann(
        **training_setup,
        max_epochs=10,
        early_stopping=EarlyStopping(
            patience=2,
            min_delta=0.99,
        ),
    )

    assert result.history.iloc[0][
        "roc_auc"
    ] > 0.01

    assert result.stopped_early
    assert result.epochs_completed == 3

    assert result.history.iloc[-1][
        "patience_counter"
    ] == 2


def test_single_epoch_training(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=1,
    )

    assert result.best_epoch == 1
    assert result.epochs_completed == 1
    assert not result.stopped_early


def test_reused_controller_rejected(
    training_setup,
) -> None:

    stopper = EarlyStopping(3, 0.001)

    stopper.update(
        0.8,
        training_setup["model"],
        1,
    )

    with pytest.raises(
        ValueError,
        match="must be unused",
    ):
        fit_ann(
            **training_setup,
            max_epochs=2,
            early_stopping=stopper,
        )


def test_restored_predictions_reproducible(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=3,
    )

    repeated = evaluate_ann(
        result.model,
        training_setup["validation_loader"],
        build_loss_function(),
        training_setup["device"],
    )

    np.testing.assert_array_equal(
        result.validation.probabilities,
        repeated.probabilities,
    )

    assert result.validation.metrics == (
        repeated.metrics
    )


def test_monotonic_best_score(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=5,
    )

    best_scores = result.history[
        "best_roc_auc"
    ].to_numpy()

    assert (
        np.diff(best_scores) >= 0
    ).all()


def test_validation_customer_coverage(
    training_setup,
) -> None:

    result = fit_ann(
        **training_setup,
        max_epochs=2,
    )

    assert len(
        result.validation.probabilities
    ) == 64

    assert len(
        result.validation.labels
    ) == 64

    assert (
        result.validation.probabilities >= 0
    ).all()

    assert (
        result.validation.probabilities <= 1
    ).all()
