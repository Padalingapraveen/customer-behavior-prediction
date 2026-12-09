
"""Tests for official ANN pipeline orchestration."""

import json

import pandas as pd
import pytest

from src.models import ann_pipeline

from src.models.ann_persistence import get_ann_paths

from src.models.ann_pipeline import (
    REQUIRED_ARTIFACTS,
    validate_output_paths,
    verify_ann_artifacts,
    publish_ann_artifacts,
    verify_saved_documentation,
    get_ann_protected_paths,
    run_ann_pipeline,
)


@pytest.fixture
def staged_paths(tmp_path) -> dict:
    """Create synthetic staged artifacts."""

    paths = get_ann_paths(
        tmp_path / "staged"
    )

    for name in REQUIRED_ARTIFACTS:

        path = paths[name]

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if name == "learning_curves":

            path.write_bytes(
                b"\x89PNG\r\n\x1a\nsynthetic"
            )

        else:

            path.write_bytes(
                f"synthetic-{name}".encode()
            )

    return paths


@pytest.fixture
def output_paths(tmp_path) -> dict:
    """Create destination paths without writing files."""

    return get_ann_paths(
        tmp_path / "official"
    )


def test_protected_paths() -> None:

    paths = get_ann_protected_paths()

    assert len(paths) == 3

    assert {
        path.name for path in paths
    } == {
        "customer_splits.csv",
        "model_experiments.csv",
        "regression_experiments.csv",
    }


def test_valid_output_paths(output_paths) -> None:

    validate_output_paths(output_paths)


def test_missing_destination(output_paths) -> None:

    del output_paths["model"]

    with pytest.raises(ValueError):
        validate_output_paths(output_paths)


def test_existing_artifact_rejected(
    output_paths,
) -> None:

    path = output_paths["model"]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(b"existing-model")

    with pytest.raises(FileExistsError):
        validate_output_paths(output_paths)

    assert path.read_bytes() == b"existing-model"


def test_duplicate_destinations(
    output_paths,
) -> None:

    output_paths["metadata"] = (
        output_paths["model"]
    )

    with pytest.raises(ValueError):
        validate_output_paths(output_paths)


def test_different_output_directories(
    output_paths,
    tmp_path,
) -> None:

    output_paths["metadata"] = (
        tmp_path / "another" / "metadata.json"
    )

    with pytest.raises(ValueError):
        validate_output_paths(output_paths)


def test_valid_staged_artifacts(
    staged_paths,
) -> None:

    verify_ann_artifacts(staged_paths)


@pytest.mark.parametrize(
    "artifact",
    REQUIRED_ARTIFACTS,
)
def test_missing_artifact(
    staged_paths,
    artifact,
) -> None:

    staged_paths[artifact].unlink()

    with pytest.raises(RuntimeError):
        verify_ann_artifacts(staged_paths)


def test_empty_artifact(staged_paths) -> None:

    staged_paths["model"].write_bytes(b"")

    with pytest.raises(RuntimeError):
        verify_ann_artifacts(staged_paths)


def test_invalid_png(staged_paths) -> None:

    staged_paths["learning_curves"].write_bytes(
        b"not-a-png"
    )

    with pytest.raises(RuntimeError):
        verify_ann_artifacts(staged_paths)


def test_publish_artifacts(
    staged_paths,
    output_paths,
) -> None:

    publish_ann_artifacts(
        staged_paths,
        output_paths,
    )

    verify_ann_artifacts(output_paths)

    for name in REQUIRED_ARTIFACTS:

        assert (
            output_paths[name].read_bytes()
            == staged_paths[name].read_bytes()
        )


def test_publish_preserves_existing_artifact(
    staged_paths,
    output_paths,
) -> None:

    destination = output_paths["metadata"]

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.write_bytes(b"existing-metadata")

    with pytest.raises(FileExistsError):

        publish_ann_artifacts(
            staged_paths,
            output_paths,
        )

    assert (
        destination.read_bytes()
        == b"existing-metadata"
    )

    assert not output_paths["model"].exists()


def test_publish_rollback(
    staged_paths,
    output_paths,
    monkeypatch,
) -> None:

    original_link = ann_pipeline.os.link

    def failing_link(source, destination):

        if destination == output_paths["metadata"]:
            raise OSError("Simulated publication failure")

        original_link(source, destination)

    monkeypatch.setattr(
        ann_pipeline.os,
        "link",
        failing_link,
    )

    with pytest.raises(OSError):

        publish_ann_artifacts(
            staged_paths,
            output_paths,
        )

    for name in REQUIRED_ARTIFACTS:

        assert not output_paths[name].exists()

        assert staged_paths[name].exists()


def test_invalid_staging_not_published(
    staged_paths,
    output_paths,
) -> None:

    staged_paths["preprocessor"].unlink()

    with pytest.raises(RuntimeError):

        publish_ann_artifacts(
            staged_paths,
            output_paths,
        )

    for name in REQUIRED_ARTIFACTS:
        assert not output_paths[name].exists()


@pytest.fixture
def documentation(staged_paths) -> tuple:
    """Create synthetic experiment documentation."""

    metadata = {
        "experiment_id": "test-ann",
        "model_name": "ann",
    }

    history = pd.DataFrame(
        {
            "epoch": [1, 2],
            "training_loss": [0.6, 0.5],
            "validation_loss": [0.55, 0.52],
        }
    )

    record = {
        "experiment_id": "test-ann",
        "timestamp": "2026-12-09T10:00:00+00:00",
        "model_name": "ann",
        "parameters": '{"dropout": 0.3}',
        "artifact_path": "ann_churn.pt",
        "preprocessor_path": "ann_preprocessor.joblib",
        "roc_auc": 0.82,
    }

    staged_paths["metadata"].write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    history.to_csv(
        staged_paths["training_history"],
        index=False,
    )

    pd.DataFrame([record]).to_csv(
        staged_paths["experiment_log"],
        index=False,
    )

    return staged_paths, metadata, history, record


def test_documentation_consistency(
    documentation,
) -> None:

    verify_saved_documentation(
        *documentation
    )


def test_metadata_mismatch(
    documentation,
) -> None:

    paths, metadata, history, record = documentation

    metadata["experiment_id"] = "different"

    with pytest.raises(RuntimeError):

        verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_history_mismatch(
    documentation,
) -> None:

    paths, metadata, history, record = documentation

    history.loc[0, "training_loss"] = 0.9

    with pytest.raises(AssertionError):

        verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_experiment_metric_mismatch(
    documentation,
) -> None:

    paths, metadata, history, record = documentation

    record["roc_auc"] = 0.9

    with pytest.raises(AssertionError):

        verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_pipeline_rejects_existing_output(
    output_paths,
) -> None:

    path = output_paths["model"]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(b"protected")

    with pytest.raises(FileExistsError):

        run_ann_pipeline(
            output_directory=path.parent
        )

    assert path.read_bytes() == b"protected"


def test_integrity_checked_after_failure(
    tmp_path,
    monkeypatch,
) -> None:

    protected = tmp_path / "protected.csv"

    protected.write_bytes(b"original")

    monkeypatch.setattr(
        ann_pipeline,
        "get_ann_protected_paths",
        lambda: [protected],
    )

    calls = []

    original_verify = (
        ann_pipeline.verify_file_integrity
    )

    def tracked_verify(hashes):

        calls.append(hashes)

        original_verify(hashes)

    def failing_load():

        raise RuntimeError(
            "Simulated dataset loading failure"
        )

    monkeypatch.setattr(
        ann_pipeline,
        "verify_file_integrity",
        tracked_verify,
    )

    monkeypatch.setattr(
        ann_pipeline,
        "load_ann_training_frames",
        failing_load,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated dataset",
    ):

        run_ann_pipeline(
            output_directory=tmp_path / "official"
        )

    assert len(calls) == 1

    assert protected.read_bytes() == b"original"
