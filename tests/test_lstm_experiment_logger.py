
"""Unit tests for structured LSTM experiment logging."""

import json

import numpy as np
import pandas as pd
import pytest

from src.models.lstm_experiment_logger import (
    LSTM_EXPERIMENT_COLUMNS,
    log_lstm_experiment,
    validate_lstm_experiment,
)


@pytest.fixture
def record() -> dict:
    """Create a valid synthetic regression experiment."""

    return {
        "experiment_id": "lstm-test-001",
        "timestamp": "2026-12-09T10:00:00+00:00",
        "model_name": "lstm",
        "random_seed": 42,
        "training_customers": 100,
        "validation_customers": 20,
        "input_dim": 11,
        "cv_folds": 5,
        "best_epoch": 20,
        "epochs_completed": 30,
        "stopped_early": True,
        "mae": 20.0,
        "rmse": 24.0,
        "r2": 0.14,
        "cv_mae_mean": 20.5,
        "cv_mae_std": 1.2,
        "cv_rmse_mean": 24.5,
        "cv_rmse_std": 1.4,
        "cv_r2_mean": 0.06,
        "cv_r2_std": 0.05,
        "oof_mae": 20.5,
        "oof_rmse": 24.6,
        "oof_r2": 0.06,
        "mean_baseline_mae": 22.0,
        "median_baseline_mae": 21.5,
        "mean_baseline_improvement_pct": 9.09,
        "median_baseline_improvement_pct": 6.98,
        "validation_loss": 19.5,
        "training_seconds": 30.0,
        "cv_seconds": 100.0,
        "parameters": json.dumps({
            "hidden_size": 32,
            "learning_rate": 0.001,
        }),
        "artifact_path": "lstm_purchase_timing.pt",
        "preprocessor_path": "lstm_preprocessor.joblib",
    }


def test_valid_record(record):
    validate_lstm_experiment(record)


def test_column_schema(record):
    assert len(LSTM_EXPERIMENT_COLUMNS) == 33
    assert set(record) == set(LSTM_EXPERIMENT_COLUMNS)


def test_negative_r2_is_valid(record):
    record["r2"] = -0.5
    record["cv_r2_mean"] = -1.2
    record["oof_r2"] = -2.0

    validate_lstm_experiment(record)


def test_negative_improvement_is_valid(record):
    record["mean_baseline_improvement_pct"] = -10.0

    validate_lstm_experiment(record)


def test_invalid_record_type():
    with pytest.raises(TypeError):
        validate_lstm_experiment([])


@pytest.mark.parametrize("column", LSTM_EXPERIMENT_COLUMNS)
def test_missing_required_field(record, column):
    del record[column]

    with pytest.raises(ValueError):
        validate_lstm_experiment(record)


@pytest.mark.parametrize(
    "column,value",
    [
        ("experiment_id", ""),
        ("model_name", "ann"),
        ("timestamp", "invalid"),
        ("timestamp", "2026-12-09T10:00:00"),
        ("parameters", "{}"),
        ("parameters", "[]"),
        ("parameters", "invalid json"),
        ("parameters", '{"value": NaN}'),
        ("training_customers", 0),
        ("validation_customers", -1),
        ("input_dim", True),
        ("cv_folds", 1),
        ("best_epoch", 31),
        ("epochs_completed", 0),
        ("random_seed", -1),
        ("random_seed", 2**32),
        ("random_seed", True),
        ("mae", -1.0),
        ("rmse", np.inf),
        ("r2", 1.1),
        ("cv_r2_mean", 1.2),
        ("oof_r2", 1.5),
        ("cv_mae_std", -0.1),
        ("cv_r2_std", -0.1),
        ("oof_mae", np.nan),
        ("validation_loss", -1.0),
        ("training_seconds", -1.0),
        ("cv_seconds", np.inf),
        ("stopped_early", "True"),
        ("artifact_path", "model.pkl"),
        ("preprocessor_path", "processor.pt"),
    ],
)
def test_invalid_record_fields(record, column, value):
    record[column] = value

    with pytest.raises(ValueError):
        validate_lstm_experiment(record)


def test_create_experiment_log(record, tmp_path):
    path = tmp_path / "experiments.csv"

    assert log_lstm_experiment(record, path) == path

    restored = pd.read_csv(path)

    assert len(restored) == 1
    assert list(restored.columns) == LSTM_EXPERIMENT_COLUMNS
    assert restored.iloc[0]["experiment_id"] == record["experiment_id"]
    assert restored.iloc[0]["mae"] == record["mae"]


def test_append_experiment(record, tmp_path):
    path = tmp_path / "experiments.csv"

    log_lstm_experiment(record, path)

    second = record.copy()
    second["experiment_id"] = "lstm-test-002"
    second["mae"] = 19.0

    log_lstm_experiment(second, path)

    restored = pd.read_csv(path)

    assert len(restored) == 2

    assert restored["experiment_id"].tolist() == [
        "lstm-test-001",
        "lstm-test-002",
    ]


def test_duplicate_experiment_rejected(record, tmp_path):
    path = tmp_path / "experiments.csv"

    log_lstm_experiment(record, path)

    original = path.read_bytes()

    with pytest.raises(ValueError):
        log_lstm_experiment(record, path)

    assert path.read_bytes() == original


def test_invalid_existing_schema(record, tmp_path):
    path = tmp_path / "experiments.csv"

    pd.DataFrame({
        "invalid": [1],
    }).to_csv(path, index=False)

    original = path.read_bytes()

    with pytest.raises(ValueError):
        log_lstm_experiment(record, path)

    assert path.read_bytes() == original


def test_existing_duplicate_ids(record, tmp_path):
    path = tmp_path / "experiments.csv"

    pd.DataFrame(
        [record, record],
        columns=LSTM_EXPERIMENT_COLUMNS,
    ).to_csv(path, index=False)

    new_record = record.copy()
    new_record["experiment_id"] = "new-experiment"

    with pytest.raises(ValueError):
        log_lstm_experiment(new_record, path)


def test_invalid_existing_record(record, tmp_path):
    path = tmp_path / "experiments.csv"

    invalid = record.copy()
    invalid["mae"] = -1.0

    pd.DataFrame(
        [invalid],
        columns=LSTM_EXPERIMENT_COLUMNS,
    ).to_csv(path, index=False)

    new_record = record.copy()
    new_record["experiment_id"] = "new-experiment"

    with pytest.raises(ValueError):
        log_lstm_experiment(new_record, path)


def test_invalid_log_suffix(record, tmp_path):
    with pytest.raises(ValueError):
        log_lstm_experiment(
            record,
            tmp_path / "experiments.json",
        )


def test_invalid_record_creates_no_file(record, tmp_path):
    path = tmp_path / "experiments.csv"

    record["mae"] = -1

    with pytest.raises(ValueError):
        log_lstm_experiment(record, path)

    assert not path.exists()


def test_preserve_string_experiment_id(record, tmp_path):
    path = tmp_path / "experiments.csv"

    record["experiment_id"] = "000123"

    log_lstm_experiment(record, path)

    restored = pd.read_csv(
        path,
        dtype={"experiment_id": str},
    )

    assert restored.iloc[0]["experiment_id"] == "000123"
