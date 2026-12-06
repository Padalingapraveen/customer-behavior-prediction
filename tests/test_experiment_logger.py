"""Tests for structured experiment logging."""

import csv
from pathlib import Path
from typing import Any

import pytest

from src.models import experiment_logger


@pytest.fixture
def experiment_result() -> dict[str, Any]:
    """Create a complete sample experiment record."""

    result = {
        column: 0
        for column in experiment_logger.EXPERIMENT_COLUMNS
    }

    result.update(
        {
            "experiment_id": "test_experiment_001",
            "timestamp": "2026-12-07T00:00:00+00:00",
            "model_name": "logistic_regression",
            "random_seed": 42,
            "training_customers": 100,
            "validation_customers": 20,
            "cv_folds": 5,
            "roc_auc": 0.85,
            "recall": 0.80,
            "parameters": "{}",
            "artifact_path": "test_model.joblib",
        }
    )

    return result


@pytest.fixture
def isolated_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Path:
    """Redirect experiment output to a temporary directory."""

    monkeypatch.setattr(
        experiment_logger,
        "get_project_path",
        lambda _: tmp_path,
    )

    return tmp_path


def test_create_experiment_log(
    experiment_result: dict[str, Any],
    isolated_directory: Path,
) -> None:
    """Verify creation of a structured CSV file."""

    path = experiment_logger.log_experiment(
        experiment_result
    )

    assert path.is_file()
    assert path.parent == isolated_directory


def test_experiment_header(
    experiment_result: dict[str, Any],
    isolated_directory: Path,
) -> None:
    """Verify the configured CSV schema."""

    path = experiment_logger.log_experiment(
        experiment_result
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == (
            experiment_logger.EXPERIMENT_COLUMNS
        )


def test_append_experiments(
    experiment_result: dict[str, Any],
    isolated_directory: Path,
) -> None:
    """Verify multiple experiments are appended."""

    path = experiment_logger.log_experiment(
        experiment_result
    )

    second = experiment_result.copy()
    second["experiment_id"] = "test_experiment_002"

    experiment_logger.log_experiment(second)

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    assert len(records) == 2

    assert records[0]["experiment_id"] == (
        "test_experiment_001"
    )

    assert records[1]["experiment_id"] == (
        "test_experiment_002"
    )


def test_missing_experiment_field(
    experiment_result: dict[str, Any],
    isolated_directory: Path,
) -> None:
    """Reject incomplete experiment records."""

    del experiment_result["roc_auc"]

    with pytest.raises(
        ValueError,
        match="Missing experiment fields",
    ):
        experiment_logger.log_experiment(
            experiment_result
        )


def test_invalid_existing_schema(
    experiment_result: dict[str, Any],
    isolated_directory: Path,
) -> None:
    """Reject an existing CSV with an incompatible schema."""

    path = experiment_logger.log_experiment(
        experiment_result
    )

    path.write_text(
        "invalid_column\nvalue\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="schema mismatch",
    ):
        experiment_logger.log_experiment(
            experiment_result
        )


def test_saved_metric_values(
    experiment_result: dict[str, Any],
    isolated_directory: Path,
) -> None:
    """Verify numerical results are persisted correctly."""

    path = experiment_logger.log_experiment(
        experiment_result
    )

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:
        record = next(csv.DictReader(file))

    assert float(record["roc_auc"]) == 0.85
    assert float(record["recall"]) == 0.80
    assert int(record["random_seed"]) == 42