
"""Tests for verified SHAP artifact publication."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.explainability import shap_pipeline
from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
    validate_publication_destinations,
    publish_shap_artifacts,
    run_shap_pipeline,
)
from src.explainability.shap_persistence import (
    get_shap_paths,
    save_shap_csv,
    save_shap_json,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
)


@pytest.fixture
def staged_artifacts(
    tmp_path: Path,
) -> dict[str, Path]:
    """Generate a synthetic collection of nine valid artifacts."""

    paths = get_shap_paths(
        tmp_path / "staging"
    )

    for path in paths.values():

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if path.suffix == ".csv":

            save_shap_csv(
                pd.DataFrame({
                    "customer_id": [1001, 1002],
                    "value": [0.1, -0.2],
                }),
                path,
            )

        elif path.suffix == ".json":

            save_shap_json(
                {"verified": True},
                path,
            )

        elif path.suffix == ".html":

            path.write_text(
                "<html><script>SHAP</script></html>",
                encoding="utf-8",
            )

        else:

            figure, axis = plt.subplots()

            try:

                axis.plot(
                    [1, 2, 3],
                    [3, 1, 2],
                )

                figure.savefig(path)

            finally:

                plt.close(figure)

    return paths


@pytest.fixture
def protected_hashes(
    tmp_path: Path,
) -> dict[Path, str]:
    """Create a protected historical artifact."""

    path = tmp_path / "historical.joblib"

    path.write_bytes(
        b"historical artifact"
    )

    return calculate_file_hashes(
        [path]
    )


def test_valid_destinations(
    tmp_path: Path,
) -> None:
    """Accept a new configured output directory."""

    paths = get_shap_paths(
        tmp_path / "output"
    )

    validate_publication_destinations(
        paths
    )

    assert not paths["metadata"].exists()


@pytest.mark.parametrize(
    "key",
    [
        "metadata",
        "global_importance",
        "summary_plot",
        "importance_plot",
        "customer_values",
        "representative_customers",
        "low_risk_force_plot",
        "high_risk_force_plot",
        "borderline_force_plot",
    ],
)
def test_existing_destination(
    tmp_path: Path,
    key: str,
) -> None:
    """Reject any existing official artifact."""

    paths = get_shap_paths(
        tmp_path
    )

    paths[key].write_bytes(
        b"protected"
    )

    with pytest.raises(FileExistsError):

        validate_publication_destinations(
            paths
        )

    assert paths[key].read_bytes() == b"protected"


def test_invalid_parent(
    tmp_path: Path,
) -> None:
    """Reject a regular file used as an output directory."""

    parent = tmp_path / "not_directory"

    parent.write_text(
        "protected",
        encoding="utf-8",
    )

    paths = get_shap_paths(parent)

    with pytest.raises(NotADirectoryError):

        validate_publication_destinations(
            paths
        )


def test_successful_publication(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> None:
    """Publish all nine verified artifacts."""

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    published = publish_shap_artifacts(
        staged_artifacts,
        outputs,
        protected_hashes,
    )

    assert published == outputs

    assert len(published) == 9

    for key, path in published.items():

        assert path.is_file()

        assert path.read_bytes() == (
            staged_artifacts[key].read_bytes()
        )


def test_missing_staged_artifact(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> None:
    """Reject incomplete staged collections."""

    staged_artifacts[
        "metadata"
    ].unlink()

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    with pytest.raises(RuntimeError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )

    assert not any(
        path.exists()
        for path in outputs.values()
    )


def test_corrupted_staged_artifact(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> None:
    """Reject corrupted staged artifacts."""

    staged_artifacts[
        "summary_plot"
    ].write_bytes(b"invalid png")

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    with pytest.raises(RuntimeError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )

    assert not any(
        path.exists()
        for path in outputs.values()
    )


def test_protected_file_modified(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> None:
    """Reject publication when historical integrity fails."""

    historical = next(
        iter(protected_hashes)
    )

    historical.write_bytes(
        b"modified"
    )

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    with pytest.raises(RuntimeError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )

    assert not any(
        path.exists()
        for path in outputs.values()
    )


def test_filename_mismatch(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> None:
    """Reject inconsistent publication filenames."""

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    outputs["metadata"] = (
        tmp_path / "output" / "different.json"
    )

    with pytest.raises(ValueError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )


def test_publication_failure_rollback(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove newly published files after a partial failure."""

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    original_link = shap_pipeline.os.link

    calls = 0

    def failing_link(
        source: Path,
        destination: Path,
    ) -> None:
        """Simulate a publication failure."""

        nonlocal calls

        calls += 1

        if calls == 4:
            raise OSError(
                "Simulated publication failure"
            )

        original_link(
            source,
            destination,
        )

    monkeypatch.setattr(
        shap_pipeline.os,
        "link",
        failing_link,
    )

    with pytest.raises(OSError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )

    assert calls == 4

    assert not any(
        path.exists()
        for path in outputs.values()
    )

    assert all(
        path.is_file()
        for path in staged_artifacts.values()
    )


def test_publication_collision(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve a destination created during publication."""

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    original_link = shap_pipeline.os.link

    calls = 0

    def collision_link(
        source: Path,
        destination: Path,
    ) -> None:
        """Simulate a concurrent destination creation."""

        nonlocal calls

        calls += 1

        if calls == 3:

            destination.write_bytes(
                b"external artifact"
            )

        original_link(
            source,
            destination,
        )

    monkeypatch.setattr(
        shap_pipeline.os,
        "link",
        collision_link,
    )

    with pytest.raises(FileExistsError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )

    remaining = [
        path
        for path in outputs.values()
        if path.exists()
    ]

    assert len(remaining) == 1

    assert remaining[0].read_bytes() == (
        b"external artifact"
    )


def test_post_publication_failure(
    tmp_path: Path,
    staged_artifacts: dict[str, Path],
    protected_hashes: dict[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rollback when final artifact verification fails."""

    outputs = get_shap_paths(
        tmp_path / "output"
    )

    original_verify = (
        shap_pipeline.verify_shap_artifacts
    )

    calls = 0

    def failing_verify(
        paths: dict[str, Path],
    ) -> None:
        """Simulate a final verification failure."""

        nonlocal calls

        calls += 1

        if calls == 2:
            raise RuntimeError(
                "Simulated final verification failure"
            )

        original_verify(paths)

    monkeypatch.setattr(
        shap_pipeline,
        "verify_shap_artifacts",
        failing_verify,
    )

    with pytest.raises(RuntimeError):

        publish_shap_artifacts(
            staged_artifacts,
            outputs,
            protected_hashes,
        )

    assert not any(
        path.exists()
        for path in outputs.values()
    )


def test_protected_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect model artifacts and split manifest."""

    artifacts = tmp_path / "artifacts"
    processed = tmp_path / "processed"

    artifacts.mkdir()
    processed.mkdir()

    model = artifacts / "model.joblib"
    model.write_bytes(b"model")

    manifest = processed / "split.csv"
    manifest.write_text(
        "customer_id\n1001\n",
        encoding="utf-8",
    )

    config = {
        "paths": {
            "model_artifacts": str(artifacts),
            "processed_data": str(processed),
        },
        "modeling": {
            "output": {
                "split_manifest": "split.csv",
            },
        },
    }

    monkeypatch.setattr(
        shap_pipeline,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        shap_pipeline,
        "get_project_path",
        lambda value: Path(value),
    )

    paths = get_shap_protected_paths()

    assert set(paths) == {
        model.resolve(),
        manifest.resolve(),
    }


def test_pipeline_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject existing output before loading the model."""

    paths = get_shap_paths(tmp_path)

    paths["metadata"].write_bytes(
        b"existing metadata"
    )

    def unexpected_load() -> None:
        """Fail if model loading is attempted."""

        pytest.fail(
            "Model should not be loaded"
        )

    monkeypatch.setattr(
        shap_pipeline,
        "load_shap_prepared_data",
        unexpected_load,
    )

    with pytest.raises(FileExistsError):

        run_shap_pipeline(tmp_path)
