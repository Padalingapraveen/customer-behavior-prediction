"""Tests for structured regression experiment logging."""

import csv
from pathlib import Path
from typing import Any

import pytest

from src.models import regression_logger


@pytest.fixture
def result() -> dict[str, Any]:
    """Create a synthetic regression experiment record."""

    return {
        "experiment_id": "experiment_001",
        "timestamp": "2026-12-01T10:00:00+00:00",
        "model_name": "clv_regression",
        "random_seed": 42,
        "training_customers": 3656,
        "validation_customers": 784,
        "cv_folds": 5,
        "cv_r2_mean": 0.65,
        "cv_r2_std": 0.04,
        "mae": 100.0,
        "rmse": 200.0,
        "r2": 0.68,
        "cv_seconds": 5.0,
        "training_seconds": 1.0,
        "parameters": '{"n_estimators": 300}',
        "artifact_path": "clv_regression_001.joblib",
    }


@pytest.fixture
def isolated_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Path:
    """Isolate test experiment logs."""

    monkeypatch.setattr(
        regression_logger,
        "get_project_path",
        lambda _: tmp_path,
    )

    return tmp_path


def test_create_log(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Verify creation of the regression experiment log."""

    path = regression_logger.log_regression_experiment(
        result
    )

    assert path.is_file()

    assert path.parent == isolated_output

    assert path.name == "regression_experiments.csv"


def test_header(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Verify the exact experiment schema."""

    path = regression_logger.log_regression_experiment(
        result
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        header = next(csv.reader(file))

    assert header == regression_logger.REGRESSION_COLUMNS


def test_append(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Verify existing experiments are preserved."""

    path = regression_logger.log_regression_experiment(
        result
    )

    second = result.copy()

    second["experiment_id"] = "experiment_002"

    regression_logger.log_regression_experiment(
        second
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 2

    assert records[0]["experiment_id"] == "experiment_001"

    assert records[1]["experiment_id"] == "experiment_002"


def test_missing_field(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Reject incomplete experiment records."""

    result.pop("r2")

    with pytest.raises(
        ValueError,
        match="Missing regression experiment fields",
    ):
        regression_logger.log_regression_experiment(
            result
        )


def test_invalid_schema(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Reject an incompatible existing CSV schema."""

    path = (
        isolated_output
        / "regression_experiments.csv"
    )

    path.write_text(
        "invalid_column\n",
        encoding="utf-8",
    )

    original = path.read_bytes()

    with pytest.raises(
        ValueError,
        match="schema mismatch",
    ):
        regression_logger.log_regression_experiment(
            result
        )

    assert path.read_bytes() == original


def test_record_values(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Verify persisted regression experiment values."""

    path = regression_logger.log_regression_experiment(
        result
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        record = next(csv.DictReader(file))

    assert record["model_name"] == "clv_regression"

    assert float(record["mae"]) == 100.0

    assert float(record["rmse"]) == 200.0

    assert float(record["r2"]) == 0.68

    assert int(record["cv_folds"]) == 5


def test_negative_r2(
    result: dict[str, Any],
    isolated_output: Path,
) -> None:
    """Preserve unsuccessful regression performance."""

    result["r2"] = -0.25

    path = regression_logger.log_regression_experiment(
        result
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        record = next(csv.DictReader(file))

    assert float(record["r2"]) == -0.25