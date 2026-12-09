
"""Leakage-safe stratified cross-validation for ANN churn models."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
)
from torch import nn

from src.models.ann_batching import (
    build_training_loader,
    build_validation_loader,
)

from src.models.ann_dataset import (
    ANNPartition,
    load_ann_training_frames,
    prepare_ann_partitions,
    validate_ann_frame,
    validate_partition_pair,
)

from src.models.ann_model import build_ann
from src.models.ann_trainer import fit_ann

from src.models.ann_training import (
    build_loss_function,
    build_optimizer,
    evaluate_ann,
    train_one_epoch,
)

from src.models.metrics import evaluate_classification

from src.utils.config import load_config
from src.utils.logger import get_logger

from src.utils.reproducibility import (
    configure_ann_runtime,
    validate_seed,
)

logger = get_logger(__name__)


@dataclass
class ANNCrossValidationResult:
    """Store fold results and out-of-fold predictions."""

    fold_results: pd.DataFrame
    oof_predictions: pd.DataFrame

    roc_auc_mean: float
    roc_auc_std: float

    recall_mean: float
    recall_std: float

    f1_mean: float
    f1_std: float

    oof_metrics: dict[str, float | int]

    cv_seconds: float


def validate_cv_settings(
    n_splits: int,
    validation_size: float,
    shuffle: bool,
    seed: int,
) -> None:
    """Validate ANN cross-validation configuration."""

    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, int)
        or n_splits < 2
    ):
        raise ValueError(
            "Cross-validation requires at least two folds"
        )

    if (
        isinstance(validation_size, bool)
        or not isinstance(validation_size, (int, float))
        or not np.isfinite(validation_size)
        or not 0 < validation_size < 1
    ):
        raise ValueError(
            "Inner validation size must be in (0, 1)"
        )

    if not isinstance(shuffle, bool):
        raise ValueError(
            "Shuffle must be boolean"
        )

    validate_seed(seed)


def split_inner_training(
    outer_train: pd.DataFrame,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create an internal stratified early stopping partition."""

    validate_ann_frame(outer_train)

    validate_cv_settings(
        n_splits=2,
        validation_size=validation_size,
        shuffle=True,
        seed=seed,
    )

    inner_train, inner_validation = train_test_split(
        outer_train,
        test_size=validation_size,
        random_state=seed,
        stratify=outer_train["churn_label"],
        shuffle=True,
    )

    inner_train = inner_train.reset_index(drop=True)

    inner_validation = inner_validation.reset_index(
        drop=True
    )

    validate_partition_pair(
        inner_train,
        inner_validation,
    )

    original_ids = set(
        outer_train["customer_id"]
    )

    combined_ids = (
        set(inner_train["customer_id"])
        | set(inner_validation["customer_id"])
    )

    if original_ids != combined_ids:
        raise RuntimeError(
            "Inner split lost customer records"
        )

    return inner_train, inner_validation


def fit_fixed_epochs(
    partition: ANNPartition,
    epochs: int,
    seed: int,
) -> tuple[nn.Module, torch.device]:
    """Train a fresh ANN without evaluation-fold feedback."""

    if (
        isinstance(epochs, bool)
        or not isinstance(epochs, int)
        or epochs <= 0
    ):
        raise ValueError(
            "Epoch count must be a positive integer"
        )

    device = configure_ann_runtime(seed)

    train_loader, sampler = build_training_loader(
        partition,
        seed=seed,
    )

    model = build_ann(
        partition.input_dim
    ).to(device)

    optimizer = build_optimizer(model)

    criterion = build_loss_function()

    for epoch in range(1, epochs + 1):

        sampler.set_epoch(epoch)

        train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

    model.eval()

    return model, device


def run_cv_fold(
    outer_train: pd.DataFrame,
    outer_evaluation: pd.DataFrame,
    fold: int,
    validation_size: float,
    seed: int,
    threshold: float,
) -> tuple[dict, pd.DataFrame]:
    """Train and evaluate one leakage-safe ANN fold."""

    validate_partition_pair(
        outer_train,
        outer_evaluation,
    )

    start_time = perf_counter()

    fold_seed = (seed + fold) % (2**32)

    logger.info(
        "Starting ANN CV fold %d | train=%d | evaluation=%d",
        fold,
        len(outer_train),
        len(outer_evaluation),
    )

    # Stage 1: Select the epoch using only outer training data.

    inner_train, inner_validation = split_inner_training(
        outer_train=outer_train,
        validation_size=validation_size,
        seed=fold_seed,
    )

    inner_data = prepare_ann_partitions(
        inner_train,
        inner_validation,
    )

    device = configure_ann_runtime(fold_seed)

    train_loader, sampler = build_training_loader(
        inner_data.train,
        seed=fold_seed,
    )

    validation_loader = build_validation_loader(
        inner_data.validation
    )

    inner_model = build_ann(
        inner_data.train.input_dim
    ).to(device)

    inner_result = fit_ann(
        model=inner_model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        sampler=sampler,
        device=device,
    )

    best_epoch = inner_result.best_epoch

    # Stage 2: Fit a fresh preprocessor on all outer training rows.
    # The outer evaluation data is transformed, never fitted.

    outer_data = prepare_ann_partitions(
        outer_train,
        outer_evaluation,
    )

    # Stage 3: Train a fresh model for the selected epoch count.
    # No outer evaluation loader is passed to training.

    model, device = fit_fixed_epochs(
        partition=outer_data.train,
        epochs=best_epoch,
        seed=fold_seed,
    )

    # Stage 4: Evaluate the untouched outer fold.

    evaluation_loader = build_validation_loader(
        outer_data.validation
    )

    result = evaluate_ann(
        model=model,
        loader=evaluation_loader,
        criterion=build_loss_function(),
        device=device,
        threshold=threshold,
    )

    np.testing.assert_array_equal(
        result.labels,
        outer_evaluation["churn_label"].to_numpy(),
    )

    predictions = pd.DataFrame(
        {
            "customer_id": outer_data.validation.customer_ids,
            "fold": fold,
            "actual": result.labels.astype(int),
            "probability": result.probabilities,
        }
    )

    predictions["predicted"] = (
        predictions["probability"] >= threshold
    ).astype(int)

    record = {
        "fold": fold,
        "random_seed": fold_seed,
        "outer_training_customers": len(outer_train),
        "inner_training_customers": len(inner_train),
        "inner_validation_customers": len(inner_validation),
        "outer_evaluation_customers": len(outer_evaluation),
        "inner_input_dim": inner_data.train.input_dim,
        "outer_input_dim": outer_data.train.input_dim,
        "best_epoch": best_epoch,
        "inner_epochs_completed": inner_result.epochs_completed,
        "inner_best_roc_auc": inner_result.best_score,
        "inner_stopped_early": inner_result.stopped_early,
        "evaluation_loss": result.loss,
        **result.metrics,
        "fold_seconds": perf_counter() - start_time,
    }

    logger.info(
        "ANN CV fold %d completed | best_epoch=%d | "
        "auc=%.6f | recall=%.6f",
        fold,
        best_epoch,
        result.metrics["roc_auc"],
        result.metrics["recall"],
    )

    return record, predictions


def validate_oof_predictions(
    predictions: pd.DataFrame,
    training_frame: pd.DataFrame,
    n_splits: int,
    threshold: float,
) -> None:
    """Verify complete and correctly aligned OOF predictions."""

    required = {
        "customer_id",
        "fold",
        "actual",
        "probability",
        "predicted",
    }

    if not required.issubset(predictions.columns):
        raise ValueError(
            "Missing OOF prediction columns"
        )

    if len(predictions) != len(training_frame):
        raise ValueError(
            "OOF customer count does not match training data"
        )

    if predictions["customer_id"].duplicated().any():
        raise ValueError(
            "Duplicate customers in OOF predictions"
        )

    if predictions["customer_id"].isna().any():
        raise ValueError(
            "Missing OOF customer identifiers"
        )

    if set(predictions["customer_id"]) != set(
        training_frame["customer_id"]
    ):
        raise ValueError(
            "OOF customer identifiers do not match"
        )

    if set(predictions["fold"]) != set(
        range(1, n_splits + 1)
    ):
        raise ValueError(
            "OOF fold coverage is incomplete"
        )

    probabilities = predictions[
        "probability"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(probabilities).all()
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
    ):
        raise ValueError(
            "Invalid OOF probabilities"
        )

    expected_labels = (
        training_frame
        .set_index("customer_id")["churn_label"]
        .reindex(predictions["customer_id"])
        .to_numpy()
    )

    if not np.array_equal(
        expected_labels,
        predictions["actual"].to_numpy(),
    ):
        raise ValueError(
            "OOF actual labels do not match training labels"
        )

    expected_predictions = (
        probabilities >= threshold
    ).astype(int)

    if not np.array_equal(
        expected_predictions,
        predictions["predicted"].to_numpy(),
    ):
        raise ValueError(
            "OOF predicted labels do not match threshold"
        )


def run_ann_cross_validation(
    training_frame: pd.DataFrame | None = None,
) -> ANNCrossValidationResult:
    """Run stratified ANN cross-validation on training customers."""

    config = load_config()

    settings = config["modeling"]["ann"][
        "cross_validation"
    ]

    seed = config["project"]["random_seed"]

    threshold = config["modeling"][
        "classification"
    ]["probability_threshold"]

    n_splits = settings["n_splits"]

    shuffle = settings["shuffle"]

    validation_size = settings[
        "early_stopping_validation_size"
    ]

    validate_cv_settings(
        n_splits=n_splits,
        validation_size=validation_size,
        shuffle=shuffle,
        seed=seed,
    )

    if training_frame is None:

        training_frame, _ = load_ann_training_frames()

    validate_ann_frame(training_frame)

    frame = (
        training_frame
        .sort_values("customer_id")
        .reset_index(drop=True)
        .copy()
    )

    labels = frame["churn_label"].to_numpy()

    if frame["churn_label"].value_counts().min() < n_splits:
        raise ValueError(
            "Insufficient customers per class for stratified CV"
        )

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )

    records = []
    predictions = []

    start_time = perf_counter()

    for fold, (train_indices, evaluation_indices) in enumerate(
        splitter.split(frame, labels),
        start=1,
    ):

        outer_train = (
            frame.iloc[train_indices]
            .reset_index(drop=True)
        )

        outer_evaluation = (
            frame.iloc[evaluation_indices]
            .reset_index(drop=True)
        )

        record, fold_predictions = run_cv_fold(
            outer_train=outer_train,
            outer_evaluation=outer_evaluation,
            fold=fold,
            validation_size=validation_size,
            seed=seed,
            threshold=threshold,
        )

        records.append(record)

        predictions.append(fold_predictions)

    fold_results = pd.DataFrame(records)

    oof_predictions = (
        pd.concat(predictions, ignore_index=True)
        .sort_values("customer_id")
        .reset_index(drop=True)
    )

    validate_oof_predictions(
        predictions=oof_predictions,
        training_frame=frame,
        n_splits=n_splits,
        threshold=threshold,
    )

    oof_metrics = evaluate_classification(
        y_true=oof_predictions["actual"].to_numpy(),
        probabilities=oof_predictions["probability"].to_numpy(),
        threshold=threshold,
    )

    result = ANNCrossValidationResult(
        fold_results=fold_results,
        oof_predictions=oof_predictions,
        roc_auc_mean=float(
            fold_results["roc_auc"].mean()
        ),
        roc_auc_std=float(
            fold_results["roc_auc"].std(ddof=0)
        ),
        recall_mean=float(
            fold_results["recall"].mean()
        ),
        recall_std=float(
            fold_results["recall"].std(ddof=0)
        ),
        f1_mean=float(
            fold_results["f1_score"].mean()
        ),
        f1_std=float(
            fold_results["f1_score"].std(ddof=0)
        ),
        oof_metrics=oof_metrics,
        cv_seconds=perf_counter() - start_time,
    )

    logger.info(
        "ANN cross-validation completed | folds=%d | "
        "auc_mean=%.6f | auc_std=%.6f | seconds=%.3f",
        n_splits,
        result.roc_auc_mean,
        result.roc_auc_std,
        result.cv_seconds,
    )

    return result
