
"""Integration tests for saved-model ANN comparison."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.models import ann_comparison

from src.models.ann_persistence import get_ann_paths

from src.models.evaluation import load_experiment_records

from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


@pytest.fixture(scope="module")
def official_context() -> dict[str, Any]:
    """Load official experiment records and protected paths."""

    paths = get_ann_paths()

    classical, regression = load_experiment_records()

    protected = (
        ann_comparison.get_comparison_protected_files(
            classical,
            regression,
            paths,
        )
    )

    protected.extend(
        [
            paths["model_comparison"],
            paths["selection_metadata"],
        ]
    )

    protected = list(dict.fromkeys(protected))

    hashes = calculate_file_hashes(protected)

    try:

        ann, metadata = ann_comparison.load_ann_records(
            paths
        )

        yield {
            "paths": paths,
            "classical": classical,
            "regression": regression,
            "ann": ann,
            "metadata": metadata,
            "hashes": hashes,
        }

    finally:

        verify_file_integrity(hashes)


@pytest.fixture(scope="module")
def validation_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the original training and validation partitions."""

    return ann_comparison.load_ann_training_frames()


@pytest.fixture
def isolated_paths(
    tmp_path: Path,
    official_context: dict[str, Any],
) -> dict[str, Path]:
    """Redirect comparison outputs without changing model paths."""

    paths = official_context["paths"].copy()

    paths["model_comparison"] = (
        tmp_path / "churn_model_comparison.csv"
    )

    paths["selection_metadata"] = (
        tmp_path / "churn_model_selection.json"
    )

    return paths


@pytest.fixture(scope="module")
def comparison_result(
    tmp_path_factory: pytest.TempPathFactory,
    official_context: dict[str, Any],
    validation_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> dict[str, Any]:
    """Execute actual saved-model comparison once."""

    directory = tmp_path_factory.mktemp(
        "ann_comparison_integration"
    )

    paths = official_context["paths"].copy()

    paths["model_comparison"] = (
        directory / "comparison.csv"
    )

    paths["selection_metadata"] = (
        directory / "selection.json"
    )

    with pytest.MonkeyPatch.context() as patch:

        patch.setattr(
            ann_comparison,
            "get_ann_paths",
            lambda: paths,
        )

        patch.setattr(
            ann_comparison,
            "load_ann_training_frames",
            lambda: validation_frames,
        )

        result = ann_comparison.run_ann_comparison()

    verify_file_integrity(
        official_context["hashes"]
    )

    return result


@pytest.fixture
def copied_ann_paths(
    tmp_path: Path,
    official_context: dict[str, Any],
) -> dict[str, Path]:
    """Copy ANN artifacts for safe corruption testing."""

    paths = {}

    for name in ann_comparison.ANN_REQUIRED_ARTIFACTS:

        original = official_context["paths"][name]

        destination = tmp_path / original.name

        shutil.copy2(original, destination)

        paths[name] = destination

    return paths


def test_actual_comparison_publication(
    comparison_result: dict[str, Any],
) -> None:
    """Verify successful real comparison publication."""

    assert comparison_result["verified_classifiers"] == 7

    assert comparison_result["protected_files"] == 17

    paths = comparison_result["paths"]

    assert paths["model_comparison"].is_file()

    assert paths["selection_metadata"].is_file()

    assert paths["model_comparison"].stat().st_size > 0

    assert paths["selection_metadata"].stat().st_size > 0


def test_actual_comparison_csv(
    comparison_result: dict[str, Any],
) -> None:
    """Verify persisted comparison records."""

    restored = pd.read_csv(
        comparison_result["paths"]["model_comparison"],
        float_precision="round_trip",
        keep_default_na=False,
    )

    pd.testing.assert_frame_equal(
        restored,
        comparison_result["comparison"],
        check_dtype=False,
        rtol=1e-7,
        atol=1e-8,
    )

    assert len(restored) == 7

    assert restored["model_name"].nunique() == 7

    assert restored["rank"].tolist() == list(
        range(1, 8)
    )

    assert restored["roc_auc"].is_monotonic_decreasing


def test_actual_selection_json(
    comparison_result: dict[str, Any],
) -> None:
    """Verify persisted provisional selection metadata."""

    restored = json.loads(
        comparison_result["paths"][
            "selection_metadata"
        ].read_text(encoding="utf-8")
    )

    assert restored == comparison_result["selection"]

    assert restored["selection_status"] == "provisional"

    assert restored["evaluation_partition"] == "validation"

    assert restored["independent_test_evaluated"] is False

    assert restored["selected_classifier"][
        "model_name"
    ] == "lightgbm"

    assert restored["ann_comparison"]["rank"] == 4


def test_actual_comparison_dataset_settings(
    comparison_result: dict[str, Any],
) -> None:
    """Verify identical evaluation settings for all models."""

    comparison = comparison_result["comparison"]

    assert comparison["training_customers"].eq(3656).all()

    assert comparison["validation_customers"].eq(784).all()

    assert comparison["random_seed"].eq(42).all()

    assert comparison["cv_folds"].eq(5).all()

    assert np.allclose(
        comparison["threshold"],
        0.5,
    )

    assert comparison["eligible_for_selection"].sum() == 5

    assert not comparison["cv_auc_target_met"].any()


def test_actual_ann_metric_consistency(
    comparison_result: dict[str, Any],
    official_context: dict[str, Any],
) -> None:
    """Verify ANN comparison metrics against official metadata."""

    comparison = comparison_result["comparison"]

    ann = comparison.loc[
        comparison["model_name"] == "ann"
    ].iloc[0]

    metrics = official_context["metadata"][
        "validation_metrics"
    ]

    for name in ann_comparison.METRIC_NAMES:

        assert np.isclose(
            ann[name],
            metrics[name],
        )

    assert bool(ann["all_targets_met"])

    assert not bool(ann["cv_auc_target_met"])


def test_actual_historical_integrity(
    official_context: dict[str, Any],
    comparison_result: dict[str, Any],
) -> None:
    """Ensure actual comparison preserves official artifacts."""

    assert comparison_result["verified_classifiers"] == 7

    assert len(official_context["hashes"]) == 19

    verify_file_integrity(
        official_context["hashes"]
    )


def test_actual_overwrite_protection(
    comparison_result: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject repeated publication to existing destinations."""

    paths = comparison_result["paths"]

    hashes = calculate_file_hashes(
        [
            paths["model_comparison"],
            paths["selection_metadata"],
        ]
    )

    monkeypatch.setattr(
        ann_comparison,
        "get_ann_paths",
        lambda: paths,
    )

    with pytest.raises(
        FileExistsError,
        match="Comparison artifact already exists",
    ):

        ann_comparison.run_ann_comparison()

    verify_file_integrity(hashes)


@pytest.mark.parametrize(
    "artifact",
    ann_comparison.ANN_REQUIRED_ARTIFACTS,
)
def test_missing_ann_artifact(
    copied_ann_paths: dict[str, Path],
    artifact: str,
) -> None:
    """Reject missing ANN artifacts."""

    copied_ann_paths[artifact].unlink()

    with pytest.raises(FileNotFoundError):

        ann_comparison.load_ann_records(
            copied_ann_paths
        )


@pytest.mark.parametrize(
    "artifact",
    ann_comparison.ANN_REQUIRED_ARTIFACTS,
)
def test_empty_ann_artifact(
    copied_ann_paths: dict[str, Path],
    artifact: str,
) -> None:
    """Reject empty ANN artifacts."""

    copied_ann_paths[artifact].write_bytes(b"")

    with pytest.raises(
        ValueError,
        match="Empty ANN artifact",
    ):

        ann_comparison.load_ann_records(
            copied_ann_paths
        )


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "model_name",
            "unknown",
            "Invalid ANN model name",
        ),
        (
            "framework",
            "tensorflow",
            "Invalid ANN framework",
        ),
        (
            "evaluation_partition",
            "test",
            "Invalid ANN evaluation partition",
        ),
        (
            "independent_test_evaluated",
            True,
            "Independent test partition must remain unused",
        ),
        (
            "selection_status",
            "final",
            "Invalid ANN selection status",
        ),
    ],
)
def test_invalid_ann_metadata(
    copied_ann_paths: dict[str, Path],
    field: str,
    value: Any,
    message: str,
) -> None:
    """Reject inconsistent ANN metadata."""

    path = copied_ann_paths["metadata"]

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata[field] = value

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):

        ann_comparison.load_ann_records(
            copied_ann_paths
        )


def test_ann_metadata_identifier_mismatch(
    copied_ann_paths: dict[str, Path],
) -> None:
    """Reject disagreement between metadata and experiment log."""

    path = copied_ann_paths["metadata"]

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["experiment_id"] = "incorrect_experiment"

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="ANN metadata mismatch: experiment_id",
    ):

        ann_comparison.load_ann_records(
            copied_ann_paths
        )


def test_ann_artifact_name_mismatch(
    copied_ann_paths: dict[str, Path],
) -> None:
    """Reject incorrect artifact names in metadata."""

    path = copied_ann_paths["metadata"]

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["artifacts"]["learning_curves"] = (
        "incorrect_learning_curves.png"
    )

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="ANN artifact name mismatch",
    ):

        ann_comparison.load_ann_records(
            copied_ann_paths
        )


def test_duplicate_ann_experiment(
    copied_ann_paths: dict[str, Path],
) -> None:
    """Reject multiple official ANN experiment records."""

    path = copied_ann_paths["experiment_log"]

    records = pd.read_csv(path)

    duplicated = pd.concat(
        [records, records],
        ignore_index=True,
    )

    duplicated.to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Exactly one official ANN experiment",
    ):

        ann_comparison.load_ann_records(
            copied_ann_paths
        )


def test_ann_validation_count_mismatch(
    official_context: dict[str, Any],
    validation_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Reject incorrect validation partition size."""

    _, validation = validation_frames

    record = official_context["ann"].iloc[0]

    with pytest.raises(
        ValueError,
        match="ANN validation customer count mismatch",
    ):

        ann_comparison.reproduce_ann_predictions(
            validation.iloc[:-1],
            record,
            official_context["paths"],
        )


def test_ann_validation_loss_mismatch(
    official_context: dict[str, Any],
    validation_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Reject inconsistent restored validation loss."""

    _, validation = validation_frames

    record = official_context["ann"].iloc[0].copy()

    record["validation_loss"] += 1.0

    with pytest.raises(
        ValueError,
        match="Restored ANN validation loss mismatch",
    ):

        ann_comparison.reproduce_ann_predictions(
            validation,
            record,
            official_context["paths"],
        )


def test_csv_publication_failure(
    isolated_paths: dict[str, Path],
    official_context: dict[str, Any],
    validation_frames: tuple[pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure failed CSV publication leaves no output artifacts."""

    def fail_csv(*args: Any, **kwargs: Any) -> None:
        """Simulate a CSV publication failure."""

        raise OSError("Simulated CSV publication failure")

    monkeypatch.setattr(
        ann_comparison,
        "get_ann_paths",
        lambda: isolated_paths,
    )

    monkeypatch.setattr(
        ann_comparison,
        "load_ann_training_frames",
        lambda: validation_frames,
    )

    monkeypatch.setattr(
        ann_comparison,
        "save_evaluation_csv",
        fail_csv,
    )

    with pytest.raises(
        OSError,
        match="Simulated CSV publication failure",
    ):

        ann_comparison.run_ann_comparison()

    assert not isolated_paths["model_comparison"].exists()

    assert not isolated_paths["selection_metadata"].exists()

    verify_file_integrity(
        official_context["hashes"]
    )


def test_json_publication_failure_rollback(
    isolated_paths: dict[str, Path],
    official_context: dict[str, Any],
    validation_frames: tuple[pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back the newly published CSV when JSON saving fails."""

    def fail_json(*args: Any, **kwargs: Any) -> None:
        """Simulate failure after successful CSV publication."""

        assert isolated_paths["model_comparison"].is_file()

        raise OSError("Simulated JSON publication failure")

    monkeypatch.setattr(
        ann_comparison,
        "get_ann_paths",
        lambda: isolated_paths,
    )

    monkeypatch.setattr(
        ann_comparison,
        "load_ann_training_frames",
        lambda: validation_frames,
    )

    monkeypatch.setattr(
        ann_comparison,
        "save_evaluation_json",
        fail_json,
    )

    with pytest.raises(
        OSError,
        match="Simulated JSON publication failure",
    ):

        ann_comparison.run_ann_comparison()

    assert not isolated_paths["model_comparison"].exists()

    assert not isolated_paths["selection_metadata"].exists()

    verify_file_integrity(
        official_context["hashes"]
    )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -0.1, 1.1],
)
def test_invalid_reproduced_probabilities(
    isolated_paths: dict[str, Path],
    official_context: dict[str, Any],
    validation_frames: tuple[pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    invalid_value: float,
) -> None:
    """Reject invalid probabilities before artifact publication."""

    _, validation = validation_frames

    probabilities = np.full(
        len(validation),
        0.5,
    )

    probabilities[0] = invalid_value

    monkeypatch.setattr(
        ann_comparison,
        "get_ann_paths",
        lambda: isolated_paths,
    )

    monkeypatch.setattr(
        ann_comparison,
        "load_ann_training_frames",
        lambda: validation_frames,
    )

    monkeypatch.setattr(
        ann_comparison,
        "reproduce_ann_predictions",
        lambda *args: probabilities,
    )

    with pytest.raises(
        ValueError,
        match="Invalid reproduced predictions: ann",
    ):

        ann_comparison.run_ann_comparison()

    assert not isolated_paths["model_comparison"].exists()

    assert not isolated_paths["selection_metadata"].exists()

    verify_file_integrity(
        official_context["hashes"]
    )
