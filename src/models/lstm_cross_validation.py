
"""Leakage-safe cross-validation for LSTM purchase timing."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split
from torch import nn

from src.models.lstm_baselines import (
    compare_timing_models,
    fit_timing_baselines,
)
from src.models.lstm_batching import build_lstm_loader
from src.models.lstm_dataset import (
    LSTMDataset,
    LSTMRawData,
    load_lstm_raw_data,
    prepare_lstm_partitions,
)
from src.models.lstm_model import (
    build_lstm,
    configure_lstm_runtime,
)
from src.models.lstm_trainer import (
    fit_lstm,
    validate_max_epochs,
)
from src.models.lstm_training import (
    build_loss_function,
    build_optimizer,
    evaluate_lstm,
    train_one_epoch,
)
from src.models.regression_metrics import evaluate_regression
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.reproducibility import validate_seed


logger = get_logger(__name__)


@dataclass
class LSTMCrossValidationResult:
    """Store fold results and out-of-fold predictions."""

    fold_results: pd.DataFrame
    oof_predictions: pd.DataFrame

    mae_mean: float
    mae_std: float

    rmse_mean: float
    rmse_std: float

    r2_mean: float
    r2_std: float

    oof_metrics: dict[str, float]

    baseline_oof_metrics: dict[
        str, dict[str, float]
    ]

    cv_seconds: float


def validate_cv_settings(
    n_splits: int,
    validation_size: float,
    shuffle: bool,
    seed: int,
) -> None:
    """Validate regression cross-validation settings."""

    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, int)
        or n_splits < 2
    ):
        raise ValueError(
            "Cross-validation requires at least two folds."
        )

    if (
        isinstance(validation_size, bool)
        or not isinstance(validation_size, (int, float))
        or not np.isfinite(validation_size)
        or not 0 < validation_size < 1
    ):
        raise ValueError(
            "Inner validation size must be in (0, 1)."
        )

    if not isinstance(shuffle, bool):
        raise ValueError("Shuffle must be boolean.")

    validate_seed(seed)


def validate_training_data(
    sequences: dict[int, pd.DataFrame],
    targets: pd.Series,
) -> None:
    """Validate customer-level regression training inputs."""

    if not sequences or targets.empty:
        raise ValueError("Training data cannot be empty.")

    if targets.index.has_duplicates:
        raise ValueError("Duplicate target customer IDs.")

    if targets.index.hasnans:
        raise ValueError("Missing target customer IDs.")

    if set(sequences) != set(targets.index):
        raise ValueError(
            "Training sequence and target mismatch."
        )

    horizon = load_config()["features"][
        "churn_window_days"
    ]

    values = targets.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite training targets.")

    if not (
        (values >= 0) & (values < horizon)
    ).all():
        raise ValueError(
            "Training targets outside prediction horizon."
        )


def create_raw_partitions(
    sequences: dict[int, pd.DataFrame],
    targets: pd.Series,
    train_ids: list[int],
    validation_ids: list[int],
) -> LSTMRawData:
    """Create disjoint raw customer partitions."""

    if not train_ids or not validation_ids:
        raise ValueError("Partitions cannot be empty.")

    if (
        len(set(train_ids)) != len(train_ids)
        or len(set(validation_ids)) != len(validation_ids)
    ):
        raise ValueError(
            "Duplicate customer IDs in partitions."
        )

    if not set(train_ids).isdisjoint(validation_ids):
        raise ValueError("Customer partitions overlap.")

    combined = set(train_ids) | set(validation_ids)

    if not combined.issubset(sequences):
        raise ValueError("Unknown sequence customer IDs.")

    if not combined.issubset(targets.index):
        raise ValueError("Unknown target customer IDs.")

    return LSTMRawData(
        train_sequences={
            customer_id: sequences[customer_id]
            for customer_id in sorted(train_ids)
        },
        validation_sequences={
            customer_id: sequences[customer_id]
            for customer_id in sorted(validation_ids)
        },
        train_targets=targets.loc[
            sorted(train_ids)
        ].copy(),
        validation_targets=targets.loc[
            sorted(validation_ids)
        ].copy(),
    )


def split_inner_training(
    outer_train_ids: list[int],
    validation_size: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Create an internal early stopping partition."""

    validate_cv_settings(
        n_splits=2,
        validation_size=validation_size,
        shuffle=True,
        seed=seed,
    )

    if len(set(outer_train_ids)) != len(outer_train_ids):
        raise ValueError("Duplicate outer training IDs.")

    inner_train, inner_validation = train_test_split(
        sorted(outer_train_ids),
        test_size=validation_size,
        random_state=seed,
        shuffle=True,
    )

    if len(inner_train) < 1 or len(inner_validation) < 2:
        raise ValueError(
            "Insufficient customers for inner validation."
        )

    if not set(inner_train).isdisjoint(inner_validation):
        raise RuntimeError("Inner customer split overlaps.")

    if (
        set(inner_train) | set(inner_validation)
    ) != set(outer_train_ids):
        raise RuntimeError("Inner split lost customers.")

    return sorted(inner_train), sorted(inner_validation)


def fit_fixed_epochs(
    dataset: LSTMDataset,
    epochs: int,
    seed: int,
) -> tuple[nn.Module, torch.device]:
    """Train a fresh model without evaluation-fold feedback."""

    validate_max_epochs(epochs)

    device = configure_lstm_runtime(seed)

    loader = build_lstm_loader(
        dataset,
        training=True,
        seed=seed,
    )

    model = build_lstm(dataset.input_dim).to(device)

    optimizer = build_optimizer(model)
    criterion = build_loss_function()

    for _ in range(epochs):

        train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

    model.eval()

    return model, device


def run_cv_fold(
    sequences: dict[int, pd.DataFrame],
    targets: pd.Series,
    outer_train_ids: list[int],
    outer_evaluation_ids: list[int],
    fold: int,
    validation_size: float,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    """Run one nested early stopping regression fold."""

    started = perf_counter()

    fold_seed = (seed + fold) % 2**32

    if not set(outer_train_ids).isdisjoint(
        outer_evaluation_ids
    ):
        raise ValueError("Outer customer partitions overlap.")

    if len(outer_evaluation_ids) < 2:
        raise ValueError(
            "Outer evaluation requires at least two customers."
        )

    inner_train_ids, inner_validation_ids = (
        split_inner_training(
            outer_train_ids,
            validation_size,
            fold_seed,
        )
    )

    # Stage 1: Select epochs using inner validation only.
    inner_raw = create_raw_partitions(
        sequences,
        targets,
        inner_train_ids,
        inner_validation_ids,
    )

    inner = prepare_lstm_partitions(inner_raw)

    device = configure_lstm_runtime(fold_seed)

    inner_train_loader = build_lstm_loader(
        inner.train,
        training=True,
        seed=fold_seed,
    )

    inner_validation_loader = build_lstm_loader(
        inner.validation,
        training=False,
        seed=fold_seed,
    )

    inner_model = build_lstm(inner.train.input_dim)

    inner_result = fit_lstm(
        model=inner_model,
        train_loader=inner_train_loader,
        validation_loader=inner_validation_loader,
        device=device,
    )

    # Stage 2: Refit preprocessing on complete outer training.
    outer_raw = create_raw_partitions(
        sequences,
        targets,
        outer_train_ids,
        outer_evaluation_ids,
    )

    outer = prepare_lstm_partitions(outer_raw)

    # Stage 3: Train a fresh model for the selected epoch count.
    model, device = fit_fixed_epochs(
        dataset=outer.train,
        epochs=inner_result.best_epoch,
        seed=fold_seed,
    )

    evaluation_loader = build_lstm_loader(
        outer.validation,
        training=False,
        seed=fold_seed,
    )

    evaluation = evaluate_lstm(
        model=model,
        loader=evaluation_loader,
        criterion=build_loss_function(),
        device=device,
    )

    if evaluation.customer_ids != outer.validation.customer_ids:
        raise RuntimeError(
            "Outer evaluation customer alignment mismatch."
        )

    np.testing.assert_array_equal(
        evaluation.targets,
        outer.validation.targets.numpy(),
    )

    # Baselines must also be fitted on outer training only.
    baselines = fit_timing_baselines(
        outer.train.targets.numpy()
    )

    comparison = compare_timing_models(
        baselines,
        evaluation.targets,
        evaluation.predictions,
    )

    predictions = pd.DataFrame(
        {
            "customer_id": evaluation.customer_ids,
            "fold": fold,
            "actual": evaluation.targets,
            "predicted": evaluation.predictions,
            "mean_prediction": baselines.mean_days,
            "median_prediction": baselines.median_days,
        }
    )

    record = {
        "fold": fold,
        "random_seed": fold_seed,
        "outer_training_customers": len(outer.train),
        "inner_training_customers": len(inner.train),
        "inner_validation_customers": len(inner.validation),
        "outer_evaluation_customers": len(outer.validation),
        "inner_input_dim": inner.train.input_dim,
        "outer_input_dim": outer.train.input_dim,
        "best_epoch": inner_result.best_epoch,
        "inner_epochs_completed": inner_result.epochs_completed,
        "inner_best_mae": inner_result.best_score,
        "inner_stopped_early": inner_result.stopped_early,
        "evaluation_loss": evaluation.loss,
        **evaluation.metrics,
        "mean_baseline_mae": comparison["mean"]["mae"],
        "median_baseline_mae": comparison["median"]["mae"],
        "fold_seconds": perf_counter() - started,
    }

    logger.info(
        "LSTM CV fold %d completed | best_epoch=%d | "
        "mae=%.6f | rmse=%.6f | r2=%.6f",
        fold,
        inner_result.best_epoch,
        evaluation.metrics["mae"],
        evaluation.metrics["rmse"],
        evaluation.metrics["r2"],
    )

    return record, predictions


def validate_oof_predictions(
    predictions: pd.DataFrame,
    targets: pd.Series,
    n_splits: int,
) -> None:
    """Verify complete and correctly aligned OOF predictions."""

    required = {
        "customer_id",
        "fold",
        "actual",
        "predicted",
        "mean_prediction",
        "median_prediction",
    }

    if not required.issubset(predictions.columns):
        raise ValueError("Missing OOF prediction columns.")

    if len(predictions) != len(targets):
        raise RuntimeError("Incorrect OOF prediction count.")

    if predictions["customer_id"].duplicated().any():
        raise RuntimeError("Duplicate OOF customer IDs.")

    if set(predictions["customer_id"]) != set(targets.index):
        raise RuntimeError("OOF customer coverage mismatch.")

    if set(predictions["fold"]) != set(
        range(1, n_splits + 1)
    ):
        raise RuntimeError("Invalid OOF fold identifiers.")

    aligned = targets.loc[
        predictions["customer_id"].tolist()
    ].to_numpy(dtype=np.float32)

    np.testing.assert_array_equal(
        predictions["actual"].to_numpy(dtype=np.float32),
        aligned,
    )

    horizon = load_config()["features"][
        "churn_window_days"
    ]

    for column in (
        "predicted",
        "mean_prediction",
        "median_prediction",
    ):
        values = predictions[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Nonfinite OOF predictions.")

        if not (
            (values >= 0) & (values <= horizon)
        ).all():
            raise ValueError(
                "OOF predictions outside prediction horizon."
            )


def run_lstm_cross_validation(
    sequences: dict[int, pd.DataFrame] | None = None,
    targets: pd.Series | None = None,
) -> LSTMCrossValidationResult:
    """Run cross-validation using original training customers."""

    started = perf_counter()

    if (sequences is None) != (targets is None):
        raise ValueError(
            "Provide both sequences and targets or neither."
        )

    if sequences is None and targets is None:
        raw = load_lstm_raw_data()
        sequences = raw.train_sequences
        targets = raw.train_targets

    validate_training_data(sequences, targets)

    config = load_config()

    settings = config["modeling"]["lstm"][
        "cross_validation"
    ]

    n_splits = settings["n_splits"]
    shuffle = settings["shuffle"]

    validation_size = settings[
        "early_stopping_validation_size"
    ]

    seed = config["project"]["random_seed"]

    validate_cv_settings(
        n_splits,
        validation_size,
        shuffle,
        seed,
    )

    if len(targets) < 2 * n_splits:
        raise ValueError(
            "Insufficient customers for regression folds."
        )

    customer_ids = np.array(
        sorted(sequences),
        dtype=np.int64,
    )

    splitter = KFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )

    records = []
    prediction_frames = []

    for fold, (train_index, evaluation_index) in enumerate(
        splitter.split(customer_ids),
        start=1,
    ):
        record, predictions = run_cv_fold(
            sequences=sequences,
            targets=targets,
            outer_train_ids=customer_ids[
                train_index
            ].tolist(),
            outer_evaluation_ids=customer_ids[
                evaluation_index
            ].tolist(),
            fold=fold,
            validation_size=validation_size,
            seed=seed,
        )

        records.append(record)
        prediction_frames.append(predictions)

    fold_results = pd.DataFrame(records)

    oof_predictions = (
        pd.concat(
            prediction_frames,
            ignore_index=True,
        )
        .sort_values("customer_id")
        .reset_index(drop=True)
    )

    validate_oof_predictions(
        oof_predictions,
        targets,
        n_splits,
    )

    actual = oof_predictions["actual"].to_numpy()

    oof_metrics = evaluate_regression(
        actual,
        oof_predictions["predicted"].to_numpy(),
    )

    baseline_oof_metrics = {
        "mean": evaluate_regression(
            actual,
            oof_predictions["mean_prediction"].to_numpy(),
        ),
        "median": evaluate_regression(
            actual,
            oof_predictions["median_prediction"].to_numpy(),
        ),
    }

    return LSTMCrossValidationResult(
        fold_results=fold_results,
        oof_predictions=oof_predictions,
        mae_mean=float(fold_results["mae"].mean()),
        mae_std=float(fold_results["mae"].std(ddof=0)),
        rmse_mean=float(fold_results["rmse"].mean()),
        rmse_std=float(fold_results["rmse"].std(ddof=0)),
        r2_mean=float(fold_results["r2"].mean()),
        r2_std=float(fold_results["r2"].std(ddof=0)),
        oof_metrics=oof_metrics,
        baseline_oof_metrics=baseline_oof_metrics,
        cv_seconds=perf_counter() - started,
    )
