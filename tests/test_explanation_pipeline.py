"""Unit tests for explanation verification and exclusive publication."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.explainability import explanation_pipeline as pipeline
from src.explainability.explanation_persistence import (
    get_explanation_paths,
    save_explanation_csv,
    save_explanation_json,
)


@pytest.fixture
def artifacts(tmp_path: Path) -> tuple[Any, ...]:
    """Create seven valid synthetic artifacts and one protected file."""
    staged = get_explanation_paths(tmp_path / "stage")
    output = get_explanation_paths(tmp_path / "output")
    tables = {
        key: pd.DataFrame({"value": [1.25, 2.5]})
        for key in ("lime_explanations", "lime_comparison", "pdp_values")
    }
    model = {"model_name": "lightgbm"}
    payloads = {
        "lime_metadata": {
            "model": model.copy(),
            "artifacts": {key: staged[key].name for key in (
                "lime_explanations", "lime_comparison", "lime_metadata"
            )},
        },
        "pdp_metadata": {
            "model": model.copy(),
            "artifacts": {key: staged[key].name for key in (
                "pdp_values", "pdp_plot", "pdp_metadata"
            )},
        },
        "business_explanations": {"customer_count": 3},
    }
    for key, table in tables.items():
        save_explanation_csv(table, staged[key])
    for key, payload in payloads.items():
        save_explanation_json(payload, staged[key])
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fig.savefig(staged["pdp_plot"])
    plt.close(fig)
    protected = tmp_path / "protected.bin"
    protected.write_bytes(b"original")
    hashes = pipeline.calculate_file_hashes([protected])
    return staged, output, tables, payloads, hashes


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_reject_constant(constant: str) -> None:
    """Reject nonstandard JSON constants."""
    with pytest.raises(ValueError, match=constant):
        pipeline.reject_constant(constant)


def test_verify_valid(artifacts: tuple[Any, ...]) -> None:
    """Accept matching persisted records."""
    staged, _, tables, payloads, _ = artifacts
    pipeline.verify_saved_explanations(staged, tables, payloads)


@pytest.mark.parametrize("collection", ["tables", "payloads"])
def test_missing_collection(artifacts: tuple[Any, ...], collection: str) -> None:
    """Reject incomplete input collections."""
    staged, _, tables, payloads, _ = artifacts
    target = tables if collection == "tables" else payloads
    target.pop(next(iter(target)))
    with pytest.raises(ValueError, match="collection"):
        pipeline.verify_saved_explanations(staged, tables, payloads)


@pytest.mark.parametrize("key", ["lime_explanations", "lime_comparison", "pdp_values"])
def test_csv_mismatch(artifacts: tuple[Any, ...], key: str) -> None:
    """Detect changed CSV values."""
    staged, _, tables, payloads, _ = artifacts
    staged[key].write_text("value\n99\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Restored CSV mismatch"):
        pipeline.verify_saved_explanations(staged, tables, payloads)


@pytest.mark.parametrize("key", ["lime_metadata", "pdp_metadata", "business_explanations"])
def test_json_mismatch(artifacts: tuple[Any, ...], key: str) -> None:
    """Detect changed JSON values."""
    staged, _, tables, payloads, _ = artifacts
    staged[key].write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Restored JSON mismatch"):
        pipeline.verify_saved_explanations(staged, tables, payloads)


@pytest.mark.parametrize("key", ["lime_metadata", "pdp_metadata"])
def test_mapping_mismatch(artifacts: tuple[Any, ...], key: str) -> None:
    """Reject matching JSON with an incorrect artifact mapping."""
    staged, _, tables, payloads, _ = artifacts
    payloads[key]["artifacts"] = {"wrong": "wrong.csv"}
    staged[key].write_text(json.dumps(payloads[key]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Artifact mapping mismatch"):
        pipeline.verify_saved_explanations(staged, tables, payloads)


def test_model_mismatch(artifacts: tuple[Any, ...]) -> None:
    """Reject inconsistent model identities."""
    staged, _, tables, payloads, _ = artifacts
    payloads["pdp_metadata"]["model"] = {"model_name": "other"}
    staged["pdp_metadata"].write_text(json.dumps(payloads["pdp_metadata"]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="model identity mismatch"):
        pipeline.verify_saved_explanations(staged, tables, payloads)


def test_publish(artifacts: tuple[Any, ...]) -> None:
    """Publish all seven artifacts without modifying protected files."""
    staged, output, _, _, hashes = artifacts
    assert pipeline.publish_explanation_artifacts(staged, output, hashes) == output
    for key in output:
        assert output[key].read_bytes() == staged[key].read_bytes()
    pipeline.verify_file_integrity(hashes)


def test_overwrite(artifacts: tuple[Any, ...]) -> None:
    """Preserve a preexisting destination."""
    staged, output, _, _, hashes = artifacts
    path = output["lime_explanations"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        pipeline.publish_explanation_artifacts(staged, output, hashes)
    assert path.read_bytes() == b"existing"
    assert not any(p.exists() for p in output.values() if p != path)


def test_filename_mismatch(artifacts: tuple[Any, ...]) -> None:
    """Reject mismatched destination names before linking."""
    staged, output, _, _, hashes = artifacts
    output["lime_explanations"] = output["lime_explanations"].with_name("other.csv")
    with pytest.raises(ValueError, match="filename mismatch"):
        pipeline.publish_explanation_artifacts(staged, output, hashes)
    assert not any(p.exists() for p in output.values())


@pytest.mark.parametrize("failure_at", [1, 3, 7])
def test_link_rollback(
    artifacts: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch, failure_at: int
) -> None:
    """Roll back partial publication after an injected link failure."""
    staged, output, _, _, hashes = artifacts
    original_link = pipeline.os.link
    calls = 0

    def failing_link(source: Path, destination: Path) -> None:
        """Fail at a selected publication position."""
        nonlocal calls
        calls += 1
        if calls == failure_at:
            raise OSError("injected link failure")
        original_link(source, destination)

    monkeypatch.setattr(pipeline.os, "link", failing_link)
    with pytest.raises(OSError, match="injected link failure"):
        pipeline.publish_explanation_artifacts(staged, output, hashes)
    assert not any(p.exists() for p in output.values())
    assert all(p.is_file() for p in staged.values())
    pipeline.verify_file_integrity(hashes)


def test_hash_rollback(artifacts: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    """Roll back when published hash verification fails."""
    staged, output, _, _, hashes = artifacts
    original = pipeline.calculate_file_hashes

    def altered_hashes(paths: list[Path]) -> dict[Path, str]:
        """Inject a mismatch without changing linked file contents."""
        result = original(paths)
        if set(paths) == set(output.values()):
            result[paths[0]] = "incorrect"
        return result

    monkeypatch.setattr(pipeline, "calculate_file_hashes", altered_hashes)
    with pytest.raises(RuntimeError, match="Published artifact hash mismatch"):
        pipeline.publish_explanation_artifacts(staged, output, hashes)
    assert not any(p.exists() for p in output.values())
    pipeline.verify_file_integrity(hashes)


def test_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify command-line summary serialization without publishing files."""
    monkeypatch.setattr(pipeline, "run_explanation_pipeline", lambda: {"artifact_count": 7})
    pipeline.main()
    assert json.loads(capsys.readouterr().out) == {"artifact_count": 7}
