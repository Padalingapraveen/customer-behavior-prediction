
"""Tests for LSTM experiment metadata and record generation."""

import json
from datetime import datetime
from uuid import UUID

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.lstm_cross_validation import (
    LSTMCrossValidationResult,
)
from src.models.lstm_dataset import (
    LSTMRawData,
    prepare_lstm_partitions,
)
from src.models.lstm_experiment_logger import (
    LSTM_EXPERIMENT_COLUMNS,
    validate_lstm_experiment,
)
from src.models.lstm_metadata import (
    build_lstm_experiment_record,
    build_lstm_metadata,
    calculate_mae_improvement,
)
from src.models.lstm_model import build_lstm
from src.models.lstm_persistence import get_lstm_paths
from src.models.lstm_trainer import LSTMTrainingResult
from src.models.lstm_training import LSTMValidationResult
from src.models.regression_metrics import evaluate_regression
from src.utils.config import load_config


def make_sequence(customer_id):
    """Create a valid synthetic customer sequence."""

    return pd.DataFrame(
        {
            "customer_id": [customer_id, customer_id],
            "purchase_amount": [100.0, 150.0],
            "purchase_gap_days": [0.0, 10.0],
            "days_before_cutoff": [20.0, 10.0],
            "category": ["home_decor", "other"],
        }
    )


@pytest.fixture
def prepared_data():
    """Create disjoint training and validation partitions."""

    train_ids = list(range(1001, 1011))
    validation_ids = [2001, 2002, 2003, 2004]

    raw = LSTMRawData(
        train_sequences={
            customer_id: make_sequence(customer_id)
            for customer_id in train_ids
        },
        validation_sequences={
            customer_id: make_sequence(customer_id)
            for customer_id in validation_ids
        },
        train_targets=pd.Series(
            np.arange(10, 60, 5, dtype=float),
            index=train_ids,
        ),
        validation_targets=pd.Series(
            [12.0, 22.0, 32.0, 42.0],
            index=validation_ids,
        ),
    )

    return prepare_lstm_partitions(raw)


@pytest.fixture
def training_result(prepared_data):
    """Create a consistent restored training result."""

    model = build_lstm(prepared_data.train.input_dim)
    model.eval()

    targets = prepared_data.validation.targets.numpy().copy()

    predictions = np.array(
        [14.0, 20.0, 34.0, 40.0],
        dtype=np.float32,
    )

    metrics = evaluate_regression(targets, predictions)

    loss = torch.nn.functional.smooth_l1_loss(
        torch.from_numpy(predictions),
        torch.from_numpy(targets),
    ).item()

    validation = LSTMValidationResult(
        loss=loss,
        targets=targets,
        predictions=predictions,
        customer_ids=prepared_data.validation.customer_ids,
        metrics=metrics,
    )

    history = pd.DataFrame(
        [
            {
                "epoch": 1,
                "training_loss": 5.0,
                "validation_loss": 3.5,
                "mae": 4.0,
                "rmse": 4.0,
                "r2": 0.872,
                "best_mae": 4.0,
                "best_epoch": 1,
                "patience_counter": 0,
                "is_best_epoch": True,
            },
            {
                "epoch": 2,
                "training_loss": 2.5,
                "validation_loss": loss,
                **metrics,
                "best_mae": metrics["mae"],
                "best_epoch": 2,
                "patience_counter": 0,
                "is_best_epoch": True,
            },
            {
                "epoch": 3,
                "training_loss": 2.0,
                "validation_loss": 2.5,
                "mae": 3.0,
                "rmse": 3.0,
                "r2": 0.928,
                "best_mae": metrics["mae"],
                "best_epoch": 2,
                "patience_counter": 1,
                "is_best_epoch": False,
            },
        ]
    )

    return LSTMTrainingResult(
        model=model,
        history=history,
        validation=validation,
        best_epoch=2,
        best_score=metrics["mae"],
        epochs_completed=3,
        stopped_early=False,
        training_seconds=1.5,
    )


@pytest.fixture
def cv_result(prepared_data):
    """Create consistent synthetic five-fold OOF results."""

    ids = prepared_data.train.customer_ids
    actual = prepared_data.train.targets.numpy().copy()

    predicted = actual + 2.0

    fold_ids = np.repeat(
        np.arange(1, 6),
        2,
    )

    mean_predictions = np.empty(len(actual), dtype=float)
    median_predictions = np.empty(len(actual), dtype=float)

    records = []

    for fold in range(1, 6):

        evaluation_mask = fold_ids == fold
        training_mask = ~evaluation_mask

        mean_predictions[evaluation_mask] = (
            actual[training_mask].mean()
        )

        median_predictions[evaluation_mask] = (
            np.median(actual[training_mask])
        )

        metrics = evaluate_regression(
            actual[evaluation_mask],
            predicted[evaluation_mask],
        )

        records.append(
            {
                "fold": fold,
                **metrics,
            }
        )

    folds = pd.DataFrame(records)

    oof = pd.DataFrame(
        {
            "customer_id": ids,
            "fold": fold_ids,
            "actual": actual,
            "predicted": predicted,
            "mean_prediction": mean_predictions,
            "median_prediction": median_predictions,
        }
    )

    return LSTMCrossValidationResult(
        fold_results=folds,
        oof_predictions=oof,
        mae_mean=float(folds["mae"].mean()),
        mae_std=float(folds["mae"].std(ddof=0)),
        rmse_mean=float(folds["rmse"].mean()),
        rmse_std=float(folds["rmse"].std(ddof=0)),
        r2_mean=float(folds["r2"].mean()),
        r2_std=float(folds["r2"].std(ddof=0)),
        oof_metrics=evaluate_regression(
            actual,
            predicted,
        ),
        baseline_oof_metrics={
            "mean": evaluate_regression(
                actual,
                mean_predictions,
            ),
            "median": evaluate_regression(
                actual,
                median_predictions,
            ),
        },
        cv_seconds=2.5,
    )


@pytest.fixture
def artifact_paths(tmp_path):
    """Return temporary artifact destinations."""

    return get_lstm_paths(tmp_path)


@pytest.fixture
def metadata(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):
    """Build valid experiment metadata."""

    return build_lstm_metadata(
        training_result,
        cv_result,
        prepared_data,
        artifact_paths,
        experiment_id="lstm-test-experiment",
    )


# ============================================================
# MAE improvement calculation
# ============================================================


@pytest.mark.parametrize(
    "baseline, model, expected",
    [
        (10.0, 5.0, 50.0),
        (10.0, 10.0, 0.0),
        (10.0, 15.0, -50.0),
        (10.0, 0.0, 100.0),
        (20.0, 15.0, 25.0),
    ],
)
def test_mae_improvement(baseline, model, expected):

    assert calculate_mae_improvement(
        baseline,
        model,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "baseline, model",
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (10.0, -1.0),
        (np.nan, 1.0),
        (10.0, np.nan),
        (np.inf, 1.0),
        (10.0, np.inf),
    ],
)
def test_invalid_mae_improvement(baseline, model):

    with pytest.raises(
        ValueError,
        match="Invalid baseline improvement",
    ):
        calculate_mae_improvement(baseline, model)


# ============================================================
# Metadata identity and structure
# ============================================================


def test_metadata_sections(metadata):

    expected = {
        "schema_version",
        "experiment_id",
        "timestamp",
        "model_name",
        "framework",
        "task",
        "selection_status",
        "evaluation_partition",
        "independent_test_evaluated",
        "random_seed",
        "target",
        "dataset",
        "architecture",
        "preprocessing",
        "parameters",
        "training",
        "cross_validation",
        "validation_metrics",
        "baseline_comparison",
        "baseline_improvement_pct",
        "performance_targets",
        "environment",
        "artifacts",
        "limitations",
    }

    assert set(metadata) == expected


def test_metadata_identity(metadata):

    assert metadata["schema_version"] == "1.0"
    assert metadata["model_name"] == "lstm"
    assert metadata["framework"] == "pytorch"
    assert metadata["task"] == "purchase_timing_regression"
    assert metadata["experiment_id"] == "lstm-test-experiment"


def test_metadata_timestamp(metadata):

    timestamp = datetime.fromisoformat(
        metadata["timestamp"]
    )

    assert timestamp.tzinfo is not None
    assert timestamp.utcoffset().total_seconds() == 0


def test_generated_experiment_id(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    result = build_lstm_metadata(
        training_result,
        cv_result,
        prepared_data,
        artifact_paths,
    )

    assert UUID(result["experiment_id"]).version == 4


@pytest.mark.parametrize(
    "experiment_id",
    ["", " ", 123, True],
)
def test_invalid_experiment_id(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    experiment_id,
):

    with pytest.raises(ValueError, match="Invalid experiment ID"):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
            experiment_id=experiment_id,
        )


def test_evaluation_status(metadata):

    assert metadata["selection_status"] == "provisional"
    assert metadata["evaluation_partition"] == "validation"
    assert metadata["independent_test_evaluated"] is False


def test_target_metadata(metadata):

    config = load_config()
    target = metadata["target"]

    assert target["column"] == "next_purchase_days"
    assert target["unit"] == "days"
    assert target["conditional_on_purchase"] is True

    assert target["horizon_days"] == (
        config["features"]["churn_window_days"]
    )

    assert target["prediction_date"] == str(
        config["features"]["prediction_date"]
    )


def test_dataset_metadata(metadata, prepared_data):

    dataset = metadata["dataset"]

    assert dataset["training_customers"] == 10
    assert dataset["validation_customers"] == 4
    assert dataset["training_events"] == 20

    assert dataset["input_dim"] == (
        prepared_data.train.input_dim
    )


def test_architecture_metadata(metadata, training_result):

    architecture = metadata["architecture"]
    model = training_result.model

    assert architecture["input_dim"] == model.input_dim
    assert architecture["hidden_size"] == model.hidden_size
    assert architecture["num_layers"] == model.num_layers
    assert architecture["dropout"] == model.dropout.p
    assert architecture["bidirectional"] is False
    assert architecture["output_dim"] == 1

    assert architecture["max_sequence_length"] == (
        model.max_sequence_length
    )

    assert architecture["output_transform"] == (
        "sigmoid_times_horizon"
    )

    expected = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert architecture["trainable_parameters"] == expected


def test_preprocessing_metadata(metadata, prepared_data):

    preprocessing = metadata["preprocessing"]
    preprocessor = prepared_data.preprocessor

    assert preprocessing["fit_partition"] == "training"

    assert preprocessing["numeric_transform"] == (
        "log1p_standardize"
    )

    assert preprocessing["feature_names"] == list(
        preprocessor.feature_names
    )

    assert preprocessing["categories"] == list(
        preprocessor.categories
    )

    assert preprocessing["numeric_features"] == list(
        preprocessor.numeric_features
    )


def test_parameters_metadata(metadata):

    settings = load_config()["modeling"]["lstm"]

    assert "output" not in metadata["parameters"]

    for name, value in settings.items():

        if name != "output":
            assert metadata["parameters"][name] == value


def test_training_metadata(metadata, training_result):

    training = metadata["training"]

    assert training["best_epoch"] == 2
    assert training["epochs_completed"] == 3
    assert training["monitor"] == "mae"
    assert training["stopped_early"] is False

    assert training["best_score"] == pytest.approx(
        training_result.best_score
    )

    assert training["validation_loss"] == pytest.approx(
        training_result.validation.loss
    )

    assert training["training_seconds"] == 1.5


def test_validation_metrics(metadata, training_result):

    assert metadata["validation_metrics"] == pytest.approx(
        training_result.validation.metrics
    )


def test_cross_validation_metadata(metadata, cv_result):

    cv = metadata["cross_validation"]

    assert cv["folds"] == 5
    assert len(cv["fold_results"]) == 5
    assert cv["cv_seconds"] == 2.5

    for metric in ("mae", "rmse", "r2"):

        for statistic in ("mean", "std"):

            name = f"{metric}_{statistic}"

            assert cv[name] == pytest.approx(
                getattr(cv_result, name)
            )

    assert cv["oof_metrics"] == pytest.approx(
        cv_result.oof_metrics
    )


def test_baseline_comparison(metadata):

    comparison = metadata["baseline_comparison"]

    assert set(comparison) == {
        "lstm",
        "mean",
        "median",
    }

    for name in ("mean", "median"):

        expected = calculate_mae_improvement(
            comparison[name]["mae"],
            comparison["lstm"]["mae"],
        )

        assert metadata["baseline_improvement_pct"][
            name
        ] == pytest.approx(expected)


def test_oof_baseline_improvement(metadata):

    cv = metadata["cross_validation"]

    for name in ("mean", "median"):

        expected = calculate_mae_improvement(
            cv["baseline_oof_metrics"][name]["mae"],
            cv["oof_metrics"]["mae"],
        )

        assert cv["baseline_improvement_pct"][
            name
        ] == pytest.approx(expected)


def test_performance_targets(metadata):

    targets = metadata["performance_targets"]

    assert targets["prd_numeric_target_specified"] is False

    assert targets["validation_mae_beats_mean"] is True
    assert targets["validation_mae_beats_median"] is True


def test_environment_metadata(metadata):

    environment = metadata["environment"]

    for name in (
        "python",
        "pytorch",
        "scikit_learn",
        "numpy",
        "device",
    ):

        assert isinstance(environment[name], str)
        assert environment[name]

    assert environment["device"] == "cpu"


def test_artifact_metadata(metadata, artifact_paths):

    assert metadata["artifacts"] == {
        name: path.name
        for name, path in artifact_paths.items()
    }


def test_limitations_metadata(metadata):

    limitations = " ".join(metadata["limitations"]).lower()

    assert "independent test" in limitations
    assert "checkpoint selection" in limitations
    assert "conditional" in limitations
    assert "temporal generalization" in limitations
    assert "sequence limit" in limitations


def test_metadata_json_serialization(metadata):

    serialized = json.dumps(
        metadata,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored == metadata


# ============================================================
# Dataset and training consistency validation
# ============================================================


def test_preprocessor_training_count_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    prepared_data.preprocessor.training_customers_ = 9

    with pytest.raises(
        ValueError,
        match="Preprocessor training count mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_input_dimension_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    training_result.model.input_dim += 1

    with pytest.raises(
        ValueError,
        match="LSTM input dimension mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_overlapping_customers(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    prepared_data.validation.customer_ids = (
        prepared_data.train.customer_ids[0],
        *prepared_data.validation.customer_ids[1:],
    )

    with pytest.raises(
        ValueError,
        match="Training and validation overlap",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_training_history_length_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    training_result.epochs_completed = 4

    with pytest.raises(
        ValueError,
        match="Training history length mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_excessive_epoch_count(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    monkeypatch,
):

    config = load_config()

    monkeypatch.setitem(
        config["modeling"]["lstm"],
        "max_epochs",
        2,
    )

    monkeypatch.setattr(
        "src.models.lstm_metadata.load_config",
        lambda: config,
    )

    with pytest.raises(
        ValueError,
        match="Invalid completed epoch count",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_model_not_in_evaluation_mode(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    training_result.model.train()

    with pytest.raises(
        ValueError,
        match="Expected restored evaluation model",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_validation_customer_alignment(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    training_result.validation.customer_ids = tuple(
        reversed(
            training_result.validation.customer_ids
        )
    )

    with pytest.raises(
        ValueError,
        match="Validation customer alignment mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_validation_target_alignment(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    training_result.validation.targets[0] += 1.0

    with pytest.raises(AssertionError):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


@pytest.mark.parametrize(
    "metric",
    ["mae", "rmse", "r2"],
)
def test_validation_metric_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    metric,
):

    training_result.validation.metrics[metric] += 0.1

    with pytest.raises(
        ValueError,
        match="Validation metric mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_best_checkpoint_score_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    training_result.best_score += 1.0

    with pytest.raises(
        ValueError,
        match="Best checkpoint score mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


# ============================================================
# Cross-validation and OOF integrity
# ============================================================


def test_invalid_cv_fold_count(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    cv_result.fold_results = (
        cv_result.fold_results.iloc[:-1].copy()
    )

    with pytest.raises(
        ValueError,
        match="Cross-validation fold count mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


@pytest.mark.parametrize(
    "problem",
    ["missing", "duplicate", "unknown"],
)
def test_invalid_oof_coverage(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    problem,
):

    oof = cv_result.oof_predictions

    if problem == "missing":

        cv_result.oof_predictions = oof.iloc[:-1].copy()

    elif problem == "duplicate":

        oof.loc[0, "customer_id"] = (
            oof.loc[1, "customer_id"]
        )

    else:

        oof.loc[0, "customer_id"] = 99999

    with pytest.raises(
        ValueError,
        match="Invalid OOF customer coverage",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_oof_target_alignment(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    cv_result.oof_predictions.loc[0, "actual"] += 1.0

    with pytest.raises(AssertionError):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


def test_unordered_oof_customers(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
):

    cv_result.oof_predictions = (
        cv_result.oof_predictions
        .iloc[::-1]
        .reset_index(drop=True)
    )

    result = build_lstm_metadata(
        training_result,
        cv_result,
        prepared_data,
        artifact_paths,
    )

    assert result["cross_validation"][
        "oof_metrics"
    ] == pytest.approx(cv_result.oof_metrics)


@pytest.mark.parametrize(
    "metric",
    ["mae", "rmse", "r2"],
)
def test_nonfinite_cv_metrics(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    metric,
):

    cv_result.fold_results.loc[0, metric] = np.nan

    with pytest.raises(
        ValueError,
        match="Invalid CV metric",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


@pytest.mark.parametrize(
    "metric",
    ["mae", "rmse", "r2"],
)
@pytest.mark.parametrize(
    "statistic, message",
    [
        ("mean", "CV mean mismatch"),
        ("std", "CV standard deviation mismatch"),
    ],
)
def test_cv_aggregate_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    metric,
    statistic,
    message,
):

    name = f"{metric}_{statistic}"

    setattr(
        cv_result,
        name,
        getattr(cv_result, name) + 0.5,
    )

    with pytest.raises(ValueError, match=message):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


@pytest.mark.parametrize(
    "metric",
    ["mae", "rmse", "r2"],
)
def test_oof_metric_mismatch(
    training_result,
    cv_result,
    prepared_data,
    artifact_paths,
    metric,
):

    cv_result.oof_metrics[metric] += 0.1

    with pytest.raises(
        ValueError,
        match="OOF metric mismatch",
    ):

        build_lstm_metadata(
            training_result,
            cv_result,
            prepared_data,
            artifact_paths,
        )


# ============================================================
# Structured experiment record
# ============================================================


def test_experiment_record_schema(metadata):

    record = build_lstm_experiment_record(metadata)

    assert set(record) == set(LSTM_EXPERIMENT_COLUMNS)
    assert len(record) == 33

    validate_lstm_experiment(record)


def test_experiment_record_identity(metadata):

    record = build_lstm_experiment_record(metadata)

    for name in (
        "experiment_id",
        "timestamp",
        "model_name",
        "random_seed",
    ):

        assert record[name] == metadata[name]


def test_experiment_record_metrics(metadata):

    record = build_lstm_experiment_record(metadata)

    for metric in ("mae", "rmse", "r2"):

        assert record[metric] == pytest.approx(
            metadata["validation_metrics"][metric]
        )

        assert record[f"oof_{metric}"] == pytest.approx(
            metadata["cross_validation"][
                "oof_metrics"
            ][metric]
        )

        for statistic in ("mean", "std"):

            name = f"{metric}_{statistic}"

            assert record[f"cv_{name}"] == pytest.approx(
                metadata["cross_validation"][name]
            )


def test_experiment_record_parameters(metadata):

    record = build_lstm_experiment_record(metadata)

    assert json.loads(record["parameters"]) == (
        metadata["parameters"]
    )


def test_experiment_record_artifacts(metadata):

    record = build_lstm_experiment_record(metadata)

    assert record["artifact_path"] == (
        metadata["artifacts"]["model"]
    )

    assert record["preprocessor_path"] == (
        metadata["artifacts"]["preprocessor"]
    )


def test_experiment_record_baselines(metadata):

    record = build_lstm_experiment_record(metadata)

    for name in ("mean", "median"):

        assert record[f"{name}_baseline_mae"] == (
            pytest.approx(
                metadata["baseline_comparison"][name]["mae"]
            )
        )

        assert record[
            f"{name}_baseline_improvement_pct"
        ] == pytest.approx(
            metadata["baseline_improvement_pct"][name]
        )


def test_experiment_record_negative_measurements(metadata):

    metadata["validation_metrics"]["r2"] = -0.5

    metadata["baseline_improvement_pct"]["mean"] = -20.0

    record = build_lstm_experiment_record(metadata)

    assert record["r2"] == -0.5
    assert record["mean_baseline_improvement_pct"] == -20.0


def test_invalid_experiment_record(metadata):

    metadata["model_name"] = "ann"

    with pytest.raises(
        ValueError,
        match="Expected LSTM model name",
    ):

        build_lstm_experiment_record(metadata)


def test_record_does_not_modify_metadata(metadata):

    original = json.dumps(
        metadata,
        sort_keys=True,
    )

    build_lstm_experiment_record(metadata)

    assert json.dumps(
        metadata,
        sort_keys=True,
    ) == original


def test_metadata_creates_no_artifacts(
    metadata,
    artifact_paths,
):

    assert metadata["model_name"] == "lstm"

    assert all(
        not path.exists()
        for path in artifact_paths.values()
    )
