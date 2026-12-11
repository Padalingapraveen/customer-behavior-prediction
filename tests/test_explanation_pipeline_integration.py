
"""Integration tests for the Day 15 explanation pipeline."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.explainability import explanation_pipeline as pipeline
from src.explainability.explanation_persistence import (
    get_explanation_paths,
    verify_explanation_artifacts,
)
from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


@pytest.fixture(scope="module")
def protected_hashes() -> dict[Path, str]:
    """Capture historical artifact fingerprints."""
    paths = get_shap_protected_paths()

    assert len(paths) >= 63

    return calculate_file_hashes(paths)


@pytest.fixture(scope="module")
def generated(
    tmp_path_factory: pytest.TempPathFactory,
    protected_hashes: dict[Path, str],
) -> dict[str, Any]:
    """Execute the actual pipeline once."""
    root = tmp_path_factory.mktemp("explanation_pipeline")

    official = get_explanation_paths()

    existence = {
        key: path.exists()
        for key, path in official.items()
    }

    try:
        summary = pipeline.run_explanation_pipeline(root)

        paths = get_explanation_paths(root)

        yield_data = {
            "root": root,
            "summary": summary,
            "paths": paths,
            "hashes": calculate_file_hashes(
                list(paths.values())
            ),
        }

        return yield_data

    finally:
        verify_file_integrity(protected_hashes)

        assert set(get_shap_protected_paths()) == set(
            protected_hashes
        )

        assert {
            key: path.exists()
            for key, path in official.items()
        } == existence


def test_pipeline_summary(
    generated: dict[str, Any],
) -> None:
    """Verify the actual execution summary."""
    summary = generated["summary"]

    assert summary["model_name"] == "lightgbm"
    assert summary["evaluation_partition"] == "validation"
    assert summary["training_customer_count"] == 3656
    assert summary["validation_customer_count"] == 784
    assert summary["artifact_count"] == 7
    assert summary["business_customer_count"] == 3
    assert summary["protected_file_count"] >= 63
    assert summary["execution_seconds"] > 0
    assert summary["model_retrained"] is False
    assert summary["independent_test_evaluated"] is False


def test_table_counts(
    generated: dict[str, Any],
) -> None:
    """Verify expected explanation record counts."""
    assert generated["summary"]["table_rows"] == {
        "lime_explanations": 30,
        "lime_comparison": 36,
        "pdp_values": 150,
    }


def test_representative_customers(
    generated: dict[str, Any],
) -> None:
    """Verify representative customer selection."""
    assert generated["summary"]["representative_customers"] == [
        {"risk_type": "low_risk", "customer_id": 13408},
        {"risk_type": "high_risk", "customer_id": 14637},
        {"risk_type": "borderline", "customer_id": 16305},
    ]


def test_artifact_inventory(
    generated: dict[str, Any],
) -> None:
    """Verify exact publication inventory."""
    paths = generated["paths"]
    root = generated["root"]

    verify_explanation_artifacts(paths)

    assert len(paths) == 7

    assert set(paths.values()) == {
        path
        for path in root.rglob("*")
        if path.is_file()
    }

    assert generated["summary"]["artifacts"] == {
        key: str(path)
        for key, path in paths.items()
    }


def test_staging_cleanup(
    generated: dict[str, Any],
) -> None:
    """Verify temporary staging directory removal."""
    assert not list(
        generated["root"].rglob(".explanation_stage_*")
    )


def test_metadata_identity(
    generated: dict[str, Any],
    protected_hashes: dict[Path, str],
) -> None:
    """Verify shared model identity and fingerprint."""
    paths = generated["paths"]

    lime = json.loads(
        paths["lime_metadata"].read_text(encoding="utf-8")
    )

    pdp = json.loads(
        paths["pdp_metadata"].read_text(encoding="utf-8")
    )

    assert lime["model"] == pdp["model"]

    model = lime["model"]

    matching = [
        digest
        for path, digest in protected_hashes.items()
        if path.name == model["artifact_path"]
    ]

    assert matching == [model["artifact_sha256"]]

    assert model["experiment_id"] == (
        generated["summary"]["experiment_id"]
    )


def test_overwrite_protection(
    generated: dict[str, Any],
) -> None:
    """Verify repeated publication is rejected."""
    with pytest.raises(FileExistsError):
        pipeline.run_explanation_pipeline(
            generated["root"]
        )

    verify_file_integrity(generated["hashes"])


def test_actual_pipeline_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protected_hashes: dict[Path, str],
) -> None:
    """Simulate failure during actual artifact publication."""
    root = tmp_path / "rollback_output"

    output_paths = get_explanation_paths(root)

    destinations = {
        path.resolve()
        for path in output_paths.values()
    }

    official = get_explanation_paths()

    existence = {
        key: path.exists()
        for key, path in official.items()
    }

    original_link = pipeline.os.link

    publication_calls = 0

    def failing_link(
        source: Any,
        destination: Any,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Fail only during final artifact publication."""
        nonlocal publication_calls

        if Path(destination).resolve() in destinations:
            publication_calls += 1

            if publication_calls == 3:
                raise OSError(
                    "Simulated publication failure"
                )

        original_link(
            source,
            destination,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        pipeline.os,
        "link",
        failing_link,
    )

    try:
        with pytest.raises(
            OSError,
            match="Simulated publication failure",
        ):
            pipeline.run_explanation_pipeline(root)

        assert publication_calls == 3

        assert all(
            not path.exists()
            for path in output_paths.values()
        )

        assert not [
            path
            for path in root.rglob("*")
            if path.is_file()
        ]

        assert not list(
            root.rglob(".explanation_stage_*")
        )

    finally:
        verify_file_integrity(protected_hashes)

        assert set(get_shap_protected_paths()) == set(
            protected_hashes
        )

        assert {
            key: path.exists()
            for key, path in official.items()
        } == existence


def test_historical_integrity(
    generated: dict[str, Any],
    protected_hashes: dict[Path, str],
) -> None:
    """Verify historical and generated artifact integrity."""
    verify_file_integrity(protected_hashes)

    verify_file_integrity(generated["hashes"])

    assert set(get_shap_protected_paths()) == set(
        protected_hashes
    )
