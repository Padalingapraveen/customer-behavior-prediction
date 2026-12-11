"""Integration tests for actual Day 15 explanation artifacts."""

import csv
import json
from typing import Any

import numpy as np
import pytest

from src.explainability.business_explanations import build_business_explanations
from src.explainability.explanation_metadata import (
    build_lime_metadata,
    build_pdp_metadata,
)
from src.explainability.explanation_persistence import (
    COMPARISON_COLUMNS,
    LIME_COLUMNS,
    build_comparison_table,
    build_lime_table,
    get_explanation_paths,
    save_explanation_csv,
    save_explanation_json,
    validate_explanation_destinations,
    verify_explanation_artifacts,
)
from src.explainability.lime_comparison import compare_all_customers
from src.explainability.lime_dataset import load_lime_prepared_data
from src.explainability.lime_engine import (
    explain_lime_customers,
    get_lime_settings,
)
from src.explainability.pdp_engine import (
    PDP_COLUMNS,
    build_pdp_table,
    calculate_all_pdp,
    get_pdp_settings,
    plot_partial_dependence,
)
from src.explainability.shap_engine import calculate_shap_explanations
from src.explainability.shap_pipeline import get_shap_protected_paths
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)

REPRESENTATIVES = (
    ("low_risk", 13408),
    ("high_risk", 14637),
    ("borderline", 16305),
)


@pytest.fixture(scope="module")
def context(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Generate real artifacts once in an isolated temporary directory."""
    protected = get_shap_protected_paths()
    hashes = calculate_file_hashes(protected)
    official = get_explanation_paths()
    existence = {key: path.exists() for key, path in official.items()}
    root = tmp_path_factory.mktemp("day15_explanations")
    paths = get_explanation_paths(root)

    try:
        validate_explanation_destinations(paths)
        data = load_lime_prepared_data()
        original = data.shap_data.transformed_features.copy(deep=True)
        shap = calculate_shap_explanations(data.shap_data)
        settings = get_lime_settings(len(data.schema.compact_feature_names))
        lime = explain_lime_customers(
            data=data, representatives=REPRESENTATIVES, settings=settings
        )
        comparisons = compare_all_customers(
            shap, lime, data.schema, settings.num_features
        )
        pdp_settings = get_pdp_settings()
        pdp = calculate_all_pdp(data.shap_data, pdp_settings)
        tables = {
            "lime_explanations": build_lime_table(lime),
            "lime_comparison": build_comparison_table(comparisons),
            "pdp_values": build_pdp_table(pdp),
        }
        payloads = {
            "lime_metadata": build_lime_metadata(
                data, shap, lime, comparisons, settings, paths
            ),
            "pdp_metadata": build_pdp_metadata(
                data.shap_data, pdp, pdp_settings, paths
            ),
            "business_explanations": build_business_explanations(
                result=shap,
                threshold=data.shap_data.threshold,
                lime_explanations=lime,
            ),
        }
        for key, table in tables.items():
            save_explanation_csv(table, paths[key])
        for key, payload in payloads.items():
            save_explanation_json(payload, paths[key])
        paths["pdp_plot"].parent.mkdir(parents=True, exist_ok=True)
        plot_partial_dependence(pdp, paths["pdp_plot"])
        verify_explanation_artifacts(paths)
        yield {
            "root": root, "paths": paths, "data": data,
            "shap": shap, "lime": lime, "pdp": pdp,
            "tables": tables, "payloads": payloads, "hashes": hashes,
            "original": original,
        }
    finally:
        verify_file_integrity(hashes)
        assert set(get_shap_protected_paths()) == set(protected)
        assert {key: path.exists() for key, path in official.items()} == existence


def test_dataset_dimensions(context: dict[str, Any]) -> None:
    """Check actual reference and validation dimensions."""
    data = context["data"]
    assert data.training_reference.shape == (3656, 21)
    assert data.validation_features.shape == (784, 21)
    assert context["shap"].values.shape == (784, 60)
    assert set(data.training_customer_ids).isdisjoint(data.shap_data.customer_ids)


def test_artifact_inventory(context: dict[str, Any]) -> None:
    """Require exactly seven nonempty files in the temporary tree."""
    paths = context["paths"]
    assert len(paths) == 7
    assert set(paths.values()) == {
        path for path in context["root"].rglob("*") if path.is_file()
    }
    assert all(path.stat().st_size > 0 for path in paths.values())


@pytest.mark.parametrize(
    ("key", "columns", "count"),
    [
        ("lime_explanations", LIME_COLUMNS, 30),
        ("lime_comparison", COMPARISON_COLUMNS, 36),
        ("pdp_values", PDP_COLUMNS, 150),
    ],
)
def test_csv_roundtrip(
    context: dict[str, Any], key: str, columns: tuple[str, ...], count: int
) -> None:
    """Restore CSV text and independently check every scalar."""
    frame = context["tables"][key]
    with context["paths"][key].open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream, strict=True))
    assert rows[0] == list(columns)
    assert len(rows[1:]) == len(frame) == count
    for actual, expected in zip(rows[1:], frame.itertuples(index=False, name=None)):
        assert len(actual) == len(expected)
        for text, value in zip(actual, expected):
            if isinstance(value, (bool, np.bool_)):
                assert text == str(bool(value))
            elif isinstance(value, (int, np.integer)):
                assert int(text) == value
            elif isinstance(value, (float, np.floating)):
                assert float(text) == float(value)
            else:
                assert text == value


def reject_constant(value: str) -> None:
    """Reject nonstandard JSON numerical constants."""
    raise ValueError(value)


@pytest.mark.parametrize(
    "key", ["lime_metadata", "pdp_metadata", "business_explanations"]
)
def test_json_roundtrip(context: dict[str, Any], key: str) -> None:
    """Restore strict JSON and compare the complete payload."""
    restored = json.loads(
        context["paths"][key].read_text(encoding="utf-8"),
        parse_constant=reject_constant,
    )
    assert restored == context["payloads"][key]


def test_model_identity(context: dict[str, Any]) -> None:
    """Match both metadata fingerprints against the protected model."""
    lime = context["payloads"]["lime_metadata"]["model"]
    pdp = context["payloads"]["pdp_metadata"]["model"]
    assert lime == pdp
    assert lime["model_name"] == "lightgbm"
    assert lime["selection_status"] == "provisional"
    matches = [
        digest for path, digest in context["hashes"].items()
        if path.name == lime["artifact_path"]
    ]
    assert matches == [lime["artifact_sha256"]]


def test_lime_metadata(context: dict[str, Any]) -> None:
    """Verify actual LIME settings, metrics and disagreement evidence."""
    metadata = context["payloads"]["lime_metadata"]
    assert metadata["dataset"]["training_customer_count"] == 3656
    assert metadata["dataset"]["validation_customer_count"] == 784
    assert metadata["verification"]["total_perturbation_samples"] == 15000
    assert metadata["verification"]["max_compact_probability_error"] <= 1e-12
    assert metadata["summary"]["classification_agreement_count"] == 2
    assert metadata["summary"]["classification_disagreement_customers"] == [16305]
    summary = metadata["comparison"]["summary"]
    assert summary["mean_overlap_percentage"] == pytest.approx(80.0)
    assert summary["pooled_direction_agreement"] == pytest.approx(100 * 23 / 24)


def test_pdp_metadata(context: dict[str, Any]) -> None:
    """Verify all grids and their independently calculated probabilities."""
    metadata = context["payloads"]["pdp_metadata"]
    assert metadata["summary"]["total_grid_points"] == 150
    assert metadata["dataset"]["customer_count"] == 784
    assert metadata["verification"]["baseline_probability"] == pytest.approx(
        0.5743821489401717, abs=1e-12, rel=0
    )
    for result in context["pdp"]:
        assert len(result.grid_values) == 50
        np.testing.assert_allclose(
            result.probabilities, result.manual_probabilities, atol=1e-12, rtol=0
        )


def test_customer_alignment(context: dict[str, Any]) -> None:
    """Match representative IDs and probabilities across all explanations."""
    payloads = context["payloads"]
    lime = payloads["lime_metadata"]["representative_customers"]
    business = payloads["business_explanations"]["customers"]
    assert tuple((r["risk_type"], r["customer_id"]) for r in lime) == REPRESENTATIVES
    assert tuple((r["risk_type"], r["customer_id"]) for r in business) == REPRESENTATIVES
    for left, right in zip(lime, business):
        assert left["churn_probability"] == pytest.approx(
            right["churn_probability"], abs=1e-12, rel=0
        )
        assert left["predicted_class"] == right["predicted_class"]
        assert right["factor_count"] == 3


def test_metadata_artifact_names(context: dict[str, Any]) -> None:
    """Match declared artifact names to the actual temporary files."""
    for key in ("lime_metadata", "pdp_metadata"):
        for artifact, filename in context["payloads"][key]["artifacts"].items():
            assert context["paths"][artifact].name == filename


def test_plot(context: dict[str, Any]) -> None:
    """Verify the persisted PNG using the existing artifact validator."""
    assert context["paths"]["pdp_plot"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    verify_explanation_artifacts(context["paths"])


def test_no_overwrite(context: dict[str, Any]) -> None:
    """Reject repeated persistence without modifying any generated file."""
    paths = context["paths"]
    before = calculate_file_hashes(list(paths.values()))
    with pytest.raises(FileExistsError):
        validate_explanation_destinations(paths)
    with pytest.raises(FileExistsError):
        save_explanation_csv(context["tables"]["lime_explanations"], paths["lime_explanations"])
    with pytest.raises(FileExistsError):
        save_explanation_json(context["payloads"]["lime_metadata"], paths["lime_metadata"])
    verify_file_integrity(before)


def test_source_unchanged(context: dict[str, Any]) -> None:
    """Check transformed features and historical artifacts remain unchanged."""
    assert context["original"].equals(context["data"].shap_data.transformed_features)
    assert len(context["hashes"]) >= 63
    verify_file_integrity(context["hashes"])
    for key in ("lime_metadata", "pdp_metadata"):
        verification = context["payloads"][key]["verification"]
        assert verification["model_retrained"] is False
        assert verification["independent_test_evaluated"] is False
