"""Integration tests for official LSTM pipeline orchestration."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import lstm_cross_validation
from src.models import lstm_pipeline as pipeline
from src.models import lstm_trainer
from src.models.lstm_dataset import LSTMRawData
from src.models.lstm_metadata import build_lstm_experiment_record
from src.models.lstm_persistence import get_lstm_paths
from src.utils.config import load_config


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def output_paths(tmp_path) -> dict:
    """Return isolated artifact destinations."""

    return get_lstm_paths(tmp_path / "official")


@pytest.fixture
def staged_paths(tmp_path) -> dict:
    """Create synthetic staged artifacts."""

    paths = get_lstm_paths(tmp_path / "staged")

    for name in pipeline.REQUIRED_ARTIFACTS:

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
def protected_file(tmp_path) -> Path:
    """Create an isolated historical artifact."""

    path = tmp_path / "historical.csv"

    path.write_bytes(b"original-historical-data")

    return path


@pytest.fixture
def protected_hashes(protected_file) -> dict:
    """Calculate the original historical file hash."""

    return pipeline.calculate_file_hashes(
        [protected_file]
    )


@pytest.fixture
def raw_data() -> LSTMRawData:
    """Create synthetic disjoint purchase sequences."""

    def make_sequence(customer_id: int) -> pd.DataFrame:

        length = customer_id % 4 + 1

        return pd.DataFrame(
            {
                "customer_id": [customer_id] * length,
                "purchase_amount": (
                    np.arange(1, length + 1, dtype=float)
                    * customer_id
                ),
                "purchase_gap_days": np.arange(
                    length,
                    dtype=float,
                ),
                "days_before_cutoff": np.arange(
                    length,
                    0,
                    -1,
                    dtype=float,
                ),
                "category": ["home_decor"] * length,
            }
        )

    train_ids = list(range(100, 140))

    validation_ids = list(range(200, 210))

    return LSTMRawData(
        train_sequences={
            customer_id: make_sequence(customer_id)
            for customer_id in train_ids
        },
        validation_sequences={
            customer_id: make_sequence(customer_id)
            for customer_id in validation_ids
        },
        train_targets=pd.Series(
            {
                customer_id: float(customer_id % 60 + 1)
                for customer_id in train_ids
            }
        ),
        validation_targets=pd.Series(
            {
                customer_id: float(customer_id % 60 + 1)
                for customer_id in validation_ids
            }
        ),
    )


@pytest.fixture
def fast_config(monkeypatch) -> dict:
    """Limit training duration without modifying YAML."""

    config = deepcopy(load_config())

    config["modeling"]["lstm"]["max_epochs"] = 2

    monkeypatch.setattr(
        lstm_trainer,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        lstm_cross_validation,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        pipeline,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        "src.models.lstm_metadata.load_config",
        lambda: config,
    )

    return config


# ============================================================
# Historical file protection
# ============================================================


def test_protected_paths(tmp_path, monkeypatch) -> None:

    config = deepcopy(load_config())

    processed = tmp_path / "processed"

    artifacts = tmp_path / "artifacts"

    processed.mkdir()

    artifacts.mkdir()

    config["paths"]["processed_data"] = str(processed)

    config["paths"]["model_artifacts"] = str(artifacts)

    output = config["modeling"]["output"]

    required = [
        processed / output["split_manifest"],
        artifacts / output["experiment_log"],
        artifacts / output["regression_experiment_log"],
    ]

    for path in required:
        path.write_bytes(b"historical")

    nested = artifacts / "ann" / "model.pt"

    nested.parent.mkdir()

    nested.write_bytes(b"existing-model")

    monkeypatch.setattr(
        pipeline,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        pipeline,
        "get_project_path",
        lambda path: Path(path),
    )

    actual = pipeline.get_lstm_protected_paths()

    expected = {
        path.resolve()
        for path in required + [nested]
    }

    assert set(actual) == expected

    assert len(actual) == len(expected)

    assert actual == sorted(actual)


def test_missing_historical_file(
    tmp_path,
    monkeypatch,
) -> None:

    config = deepcopy(load_config())

    config["paths"]["processed_data"] = str(
        tmp_path / "processed"
    )

    config["paths"]["model_artifacts"] = str(
        tmp_path / "artifacts"
    )

    monkeypatch.setattr(
        pipeline,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        pipeline,
        "get_project_path",
        lambda path: Path(path),
    )

    with pytest.raises(FileNotFoundError):

        pipeline.get_lstm_protected_paths()


# ============================================================
# Output destination validation
# ============================================================


def test_valid_output_paths(output_paths) -> None:

    pipeline.validate_output_paths(output_paths)


@pytest.mark.parametrize(
    "artifact",
    pipeline.REQUIRED_ARTIFACTS,
)
def test_missing_destination(
    output_paths,
    artifact,
) -> None:

    del output_paths[artifact]

    with pytest.raises(ValueError):

        pipeline.validate_output_paths(output_paths)


def test_unexpected_destination(output_paths) -> None:

    output_paths["unexpected"] = (
        output_paths["model"].parent / "extra.txt"
    )

    with pytest.raises(ValueError):

        pipeline.validate_output_paths(output_paths)


@pytest.mark.parametrize(
    "artifact",
    pipeline.REQUIRED_ARTIFACTS,
)
def test_existing_destination(
    output_paths,
    artifact,
) -> None:

    path = output_paths[artifact]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(b"existing-artifact")

    with pytest.raises(FileExistsError):

        pipeline.validate_output_paths(output_paths)

    assert path.read_bytes() == b"existing-artifact"


@pytest.mark.parametrize(
    "artifact",
    pipeline.REQUIRED_ARTIFACTS,
)
def test_invalid_suffix(
    output_paths,
    artifact,
) -> None:

    output_paths[artifact] = (
        output_paths[artifact].with_suffix(".invalid")
    )

    with pytest.raises(
        ValueError,
        match="Invalid artifact suffix",
    ):

        pipeline.validate_output_paths(output_paths)


def test_duplicate_destinations(output_paths) -> None:

    output_paths["training_history"] = (
        output_paths["experiment_log"]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate artifact destinations",
    ):

        pipeline.validate_output_paths(output_paths)


def test_different_output_directories(
    output_paths,
    tmp_path,
) -> None:

    output_paths["metadata"] = (
        tmp_path / "another" / "metadata.json"
    )

    with pytest.raises(
        ValueError,
        match="share an output directory",
    ):

        pipeline.validate_output_paths(output_paths)


def test_invalid_parent(
    output_paths,
    tmp_path,
) -> None:

    parent = tmp_path / "not-a-directory"

    parent.write_bytes(b"file")

    output_paths["model"] = parent / "model.pt"

    with pytest.raises(
        ValueError,
        match="Invalid artifact parent",
    ):

        pipeline.validate_output_paths(output_paths)


# ============================================================
# Staged artifact integrity
# ============================================================


def test_valid_staged_artifacts(staged_paths) -> None:

    pipeline.verify_lstm_artifacts(staged_paths)


@pytest.mark.parametrize(
    "artifact",
    pipeline.REQUIRED_ARTIFACTS,
)
def test_missing_artifact(
    staged_paths,
    artifact,
) -> None:

    staged_paths[artifact].unlink()

    with pytest.raises(RuntimeError):

        pipeline.verify_lstm_artifacts(staged_paths)


@pytest.mark.parametrize(
    "artifact",
    pipeline.REQUIRED_ARTIFACTS,
)
def test_empty_artifact(
    staged_paths,
    artifact,
) -> None:

    staged_paths[artifact].write_bytes(b"")

    with pytest.raises(RuntimeError):

        pipeline.verify_lstm_artifacts(staged_paths)


def test_invalid_png(staged_paths) -> None:

    staged_paths["learning_curves"].write_bytes(
        b"invalid-png"
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid LSTM learning curve PNG",
    ):

        pipeline.verify_lstm_artifacts(staged_paths)


# ============================================================
# Safe artifact publication
# ============================================================


def test_publish_artifacts(
    staged_paths,
    output_paths,
    protected_hashes,
) -> None:

    pipeline.publish_lstm_artifacts(
        staged_paths,
        output_paths,
        protected_hashes,
    )

    pipeline.verify_lstm_artifacts(output_paths)

    for name in pipeline.REQUIRED_ARTIFACTS:

        assert (
            output_paths[name].read_bytes()
            == staged_paths[name].read_bytes()
        )

    pipeline.verify_file_integrity(protected_hashes)


def test_publish_preserves_existing_artifact(
    staged_paths,
    output_paths,
    protected_hashes,
) -> None:

    destination = output_paths["metadata"]

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.write_bytes(b"existing-metadata")

    with pytest.raises(FileExistsError):

        pipeline.publish_lstm_artifacts(
            staged_paths,
            output_paths,
            protected_hashes,
        )

    assert destination.read_bytes() == b"existing-metadata"

    for name in pipeline.REQUIRED_ARTIFACTS:

        if name != "metadata":

            assert not output_paths[name].exists()


def test_invalid_staging_not_published(
    staged_paths,
    output_paths,
    protected_hashes,
) -> None:

    staged_paths["preprocessor"].unlink()

    with pytest.raises(RuntimeError):

        pipeline.publish_lstm_artifacts(
            staged_paths,
            output_paths,
            protected_hashes,
        )

    assert all(
        not path.exists()
        for path in output_paths.values()
    )


@pytest.mark.parametrize(
    "failed_artifact",
    pipeline.REQUIRED_ARTIFACTS,
)
def test_publication_rollback(
    staged_paths,
    output_paths,
    protected_hashes,
    failed_artifact,
    monkeypatch,
) -> None:

    original_link = pipeline.os.link

    def failing_link(source, destination):

        if destination == output_paths[failed_artifact]:

            raise OSError("Simulated publication failure")

        original_link(source, destination)

    monkeypatch.setattr(
        pipeline.os,
        "link",
        failing_link,
    )

    with pytest.raises(
        OSError,
        match="Simulated publication failure",
    ):

        pipeline.publish_lstm_artifacts(
            staged_paths,
            output_paths,
            protected_hashes,
        )

    assert all(
        not path.exists()
        for path in output_paths.values()
    )

    assert all(
        path.exists()
        for path in staged_paths.values()
    )

    pipeline.verify_file_integrity(protected_hashes)


def test_historical_change_triggers_rollback(
    staged_paths,
    output_paths,
    protected_file,
    protected_hashes,
) -> None:

    protected_file.write_bytes(b"changed-historical-data")

    with pytest.raises(RuntimeError):

        pipeline.publish_lstm_artifacts(
            staged_paths,
            output_paths,
            protected_hashes,
        )

    assert all(
        not path.exists()
        for path in output_paths.values()
    )


def test_published_hash_mismatch(
    staged_paths,
    output_paths,
    protected_hashes,
    monkeypatch,
) -> None:

    original_hashes = pipeline.calculate_file_hashes

    def mismatched_hashes(paths):

        hashes = original_hashes(paths)

        if output_paths["model"] in hashes:

            hashes[output_paths["model"]] = "0" * 64

        return hashes

    monkeypatch.setattr(
        pipeline,
        "calculate_file_hashes",
        mismatched_hashes,
    )

    with pytest.raises(
        RuntimeError,
        match="Published artifact mismatch",
    ):

        pipeline.publish_lstm_artifacts(
            staged_paths,
            output_paths,
            protected_hashes,
        )

    assert all(
        not path.exists()
        for path in output_paths.values()
    )


# ============================================================
# Pipeline failure handling
# ============================================================


def test_pipeline_rejects_existing_output(
    output_paths,
    monkeypatch,
) -> None:

    path = output_paths["model"]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_bytes(b"existing-model")

    def unexpected_load():

        pytest.fail("Dataset loading must not occur.")

    monkeypatch.setattr(
        pipeline,
        "load_lstm_raw_data",
        unexpected_load,
    )

    with pytest.raises(FileExistsError):

        pipeline.run_lstm_pipeline(
            output_directory=path.parent
        )

    assert path.read_bytes() == b"existing-model"


def test_integrity_checked_after_failure(
    tmp_path,
    protected_file,
    monkeypatch,
) -> None:

    monkeypatch.setattr(
        pipeline,
        "get_lstm_protected_paths",
        lambda: [protected_file],
    )

    original_verify = pipeline.verify_file_integrity

    calls = []

    def tracked_verify(hashes):

        calls.append(hashes)

        original_verify(hashes)

    def failing_load():

        raise RuntimeError(
            "Simulated dataset loading failure"
        )

    monkeypatch.setattr(
        pipeline,
        "verify_file_integrity",
        tracked_verify,
    )

    monkeypatch.setattr(
        pipeline,
        "load_lstm_raw_data",
        failing_load,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated dataset loading failure",
    ):

        pipeline.run_lstm_pipeline(
            output_directory=tmp_path / "official"
        )

    assert len(calls) == 1

    assert protected_file.read_bytes() == (
        b"original-historical-data"
    )


# ============================================================
# Complete pipeline integration
# ============================================================


@pytest.fixture
def completed_pipeline(
    tmp_path,
    raw_data,
    fast_config,
    protected_file,
    monkeypatch,
) -> dict:
    """Execute the real pipeline using isolated synthetic data."""

    output_directory = tmp_path / "official"

    original_hashes = pipeline.calculate_file_hashes(
        [protected_file]
    )

    monkeypatch.setattr(
        pipeline,
        "get_lstm_protected_paths",
        lambda: [protected_file],
    )

    monkeypatch.setattr(
        pipeline,
        "load_lstm_raw_data",
        lambda: raw_data,
    )

    original_cv = pipeline.run_lstm_cross_validation

    original_fit = pipeline.fit_lstm

    captured = {}

    def tracked_cv(sequences, targets):

        assert set(sequences) == set(
            raw_data.train_sequences
        )

        assert not set(sequences).intersection(
            raw_data.validation_sequences
        )

        pd.testing.assert_series_equal(
            targets,
            raw_data.train_targets,
        )

        captured["cv"] = original_cv(
            sequences=sequences,
            targets=targets,
        )

        return captured["cv"]

    def tracked_fit(**kwargs):

        captured["result"] = original_fit(**kwargs)

        return captured["result"]

    monkeypatch.setattr(
        pipeline,
        "run_lstm_cross_validation",
        tracked_cv,
    )

    monkeypatch.setattr(
        pipeline,
        "fit_lstm",
        tracked_fit,
    )

    metadata = pipeline.run_lstm_pipeline(
        output_directory=output_directory
    )

    paths = get_lstm_paths(output_directory)

    pipeline.verify_file_integrity(original_hashes)

    return {
        "metadata": metadata,
        "paths": paths,
        "raw": raw_data,
        "result": captured["result"],
        "cv": captured["cv"],
        "config": fast_config,
    }


def test_complete_pipeline(completed_pipeline) -> None:

    metadata = completed_pipeline["metadata"]

    paths = completed_pipeline["paths"]

    result = completed_pipeline["result"]

    cv = completed_pipeline["cv"]

    raw = completed_pipeline["raw"]

    pipeline.verify_lstm_artifacts(paths)

    assert len(paths) == 6

    assert metadata["model_name"] == "lstm"

    assert metadata["framework"] == "pytorch"

    assert metadata["selection_status"] == "provisional"

    assert metadata["evaluation_partition"] == "validation"

    assert metadata["independent_test_evaluated"] is False

    assert metadata["dataset"]["training_customers"] == 40

    assert metadata["dataset"]["validation_customers"] == 10

    assert metadata["dataset"]["input_dim"] == 11

    assert metadata["training"]["epochs_completed"] == 2

    assert metadata["cross_validation"]["folds"] == 5

    assert len(cv.oof_predictions) == 40

    assert metadata["validation_metrics"] == pytest.approx(
        result.validation.metrics
    )

    assert metadata["artifacts"] == {
        name: path.name
        for name, path in paths.items()
    }

    assert set(cv.oof_predictions["customer_id"]) == set(
        raw.train_sequences
    )

    assert not set(cv.oof_predictions["customer_id"]).intersection(
        raw.validation_sequences
    )

    assert not list(
        paths["model"].parent.glob(".lstm_staging_*")
    )

    restored_metadata = json.loads(
        paths["metadata"].read_text(encoding="utf-8")
    )

    assert restored_metadata == metadata

    record = build_lstm_experiment_record(metadata)

    pipeline.verify_saved_documentation(
        paths,
        metadata,
        result.history,
        record,
    )

    data = pipeline.prepare_lstm_partitions(raw)

    device = pipeline.configure_lstm_runtime(42)

    pipeline.verify_restored_predictions(
        paths,
        raw,
        data,
        result,
        device,
    )


# ============================================================
# Documentation verification failures
# ============================================================


@pytest.fixture
def documentation(
    completed_pipeline,
    tmp_path,
) -> tuple:
    """Create isolated copies of genuine pipeline documentation."""

    original = completed_pipeline["paths"]

    paths = get_lstm_paths(tmp_path / "documentation")

    for name in (
        "metadata",
        "training_history",
        "experiment_log",
    ):

        paths[name].parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        paths[name].write_bytes(
            original[name].read_bytes()
        )

    metadata = deepcopy(
        completed_pipeline["metadata"]
    )

    history = completed_pipeline["result"].history.copy()

    record = build_lstm_experiment_record(metadata)

    return paths, metadata, history, record


def test_documentation_consistency(documentation) -> None:

    pipeline.verify_saved_documentation(*documentation)


def test_metadata_mismatch(documentation) -> None:

    paths, metadata, history, record = documentation

    metadata["experiment_id"] = "different-experiment"

    with pytest.raises(
        RuntimeError,
        match="metadata restoration mismatch",
    ):

        pipeline.verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_history_mismatch(documentation) -> None:

    paths, metadata, history, record = documentation

    history.loc[0, "training_loss"] += 1.0

    with pytest.raises(AssertionError):

        pipeline.verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_experiment_metric_mismatch(documentation) -> None:

    paths, metadata, history, record = documentation

    record["mae"] += 1.0

    with pytest.raises(AssertionError):

        pipeline.verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_experiment_schema_mismatch(documentation) -> None:

    paths, metadata, history, record = documentation

    frame = pd.read_csv(paths["experiment_log"])

    frame = frame.drop(columns=["mae"])

    frame.to_csv(
        paths["experiment_log"],
        index=False,
    )

    with pytest.raises(
        RuntimeError,
        match="experiment log schema mismatch",
    ):

        pipeline.verify_saved_documentation(
            paths,
            metadata,
            history,
            record,
        )


def test_restored_prediction_mismatch(
    completed_pipeline,
) -> None:

    paths = completed_pipeline["paths"]

    raw = completed_pipeline["raw"]

    result = completed_pipeline["result"]

    data = pipeline.prepare_lstm_partitions(raw)

    device = pipeline.configure_lstm_runtime(42)

    result.validation.predictions[0] += 1.0

    with pytest.raises(AssertionError):

        pipeline.verify_restored_predictions(
            paths,
            raw,
            data,
            result,
            device,
        )