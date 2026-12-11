"""Generate, verify and publish Day 15 explanation artifacts."""

import csv
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import matplotlib
import pandas as pd

from src.explainability.business_explanations import build_business_explanations
from src.explainability.explanation_metadata import (
    build_lime_metadata,
    build_pdp_metadata,
)
from src.explainability.explanation_persistence import (
    build_comparison_table,
    build_lime_table,
    csv_field,
    get_explanation_paths,
    save_explanation_csv,
    save_explanation_json,
    validate_explanation_destinations,
    verify_explanation_artifacts,
)
from src.explainability.lime_comparison import compare_all_customers
from src.explainability.lime_dataset import load_lime_prepared_data
from src.explainability.lime_engine import explain_lime_customers, get_lime_settings
from src.explainability.pdp_engine import (
    build_pdp_table,
    calculate_all_pdp,
    get_pdp_settings,
    plot_partial_dependence,
)
from src.explainability.shap_customers import select_representative_customers
from src.explainability.shap_engine import calculate_shap_explanations
from src.explainability.shap_pipeline import get_shap_protected_paths
from src.models.evaluation_pipeline import calculate_file_hashes, verify_file_integrity

logger = logging.getLogger(__name__)


def reject_constant(value: str) -> None:
    """Reject nonstandard JSON constants."""
    raise ValueError(value)


def verify_saved_explanations(
    paths: dict[str, Path],
    tables: dict[str, pd.DataFrame],
    payloads: dict[str, dict[str, Any]],
) -> None:
    """Verify complete CSV and JSON round trips and artifact names."""
    verify_explanation_artifacts(paths)
    if set(tables) != {"lime_explanations", "lime_comparison", "pdp_values"}:
        raise ValueError("Invalid explanation table collection")
    if set(payloads) != {"lime_metadata", "pdp_metadata", "business_explanations"}:
        raise ValueError("Invalid explanation JSON collection")
    for key, frame in tables.items():
        with paths[key].open(encoding="utf-8", newline="") as stream:
            restored = list(csv.reader(stream, strict=True))
        expected = [list(frame.columns)]
        expected.extend(
            [csv_field(value) for value in row]
            for row in frame.itertuples(index=False, name=None)
        )
        if restored != expected:
            raise RuntimeError(f"Restored CSV mismatch: {key}")
    for key, payload in payloads.items():
        restored = json.loads(
            paths[key].read_text(encoding="utf-8"),
            parse_constant=reject_constant,
        )
        if restored != payload:
            raise RuntimeError(f"Restored JSON mismatch: {key}")
    for section, keys in (
        ("lime_metadata", ("lime_explanations", "lime_comparison", "lime_metadata")),
        ("pdp_metadata", ("pdp_values", "pdp_plot", "pdp_metadata")),
    ):
        if payloads[section]["artifacts"] != {key: paths[key].name for key in keys}:
            raise RuntimeError(f"Artifact mapping mismatch: {section}")
    if payloads["lime_metadata"]["model"] != payloads["pdp_metadata"]["model"]:
        raise RuntimeError("Explanation model identity mismatch")


def publish_explanation_artifacts(
    staged_paths: dict[str, Path],
    output_paths: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> dict[str, Path]:
    """Publish exclusively and roll back newly linked files on failure."""
    verify_explanation_artifacts(staged_paths)
    validate_explanation_destinations(output_paths)
    verify_file_integrity(protected_hashes)
    staged_hashes = calculate_file_hashes(list(staged_paths.values()))
    protected = {path.resolve() for path in protected_hashes}
    for key, destination in output_paths.items():
        if destination.resolve() in protected:
            raise ValueError("Destination overlaps protected artifact")
        if destination.name != staged_paths[key].name:
            raise ValueError(f"Artifact filename mismatch: {key}")
    published: dict[str, Path] = {}
    try:
        for key, destination in output_paths.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(staged_paths[key], destination)
            published[key] = destination
        verify_explanation_artifacts(published)
        hashes = calculate_file_hashes(list(published.values()))
        for key, destination in published.items():
            if hashes[destination] != staged_hashes[staged_paths[key]]:
                raise RuntimeError(f"Published artifact hash mismatch: {key}")
        verify_file_integrity(protected_hashes)
    except BaseException:
        for destination in reversed(list(published.values())):
            destination.unlink(missing_ok=True)
        logger.exception("Explanation publication failed; new files rolled back")
        raise
    return published


def run_explanation_pipeline(
    output_directory: Path | None = None,
) -> dict[str, Any]:
    """Execute the validation-only explanation pipeline."""
    started = perf_counter()
    matplotlib.use("Agg")
    if output_directory is not None:
        output_directory = Path(output_directory).absolute()
    output_paths = get_explanation_paths(output_directory)
    validate_explanation_destinations(output_paths)
    protected_hashes = calculate_file_hashes(get_shap_protected_paths())
    logger.info("Starting pipeline with %d protected files", len(protected_hashes))
    try:
        data = load_lime_prepared_data()
        shap = calculate_shap_explanations(data.shap_data)
        customers = select_representative_customers(shap, data.shap_data.threshold)
        representatives = tuple(
            (str(row.risk_type), int(row.customer_id))
            for row in customers.itertuples(index=False)
        )
        settings = get_lime_settings(len(data.schema.compact_feature_names))
        lime = explain_lime_customers(
            data=data, representatives=representatives, settings=settings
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
                data, shap, lime, comparisons, settings, output_paths
            ),
            "pdp_metadata": build_pdp_metadata(
                data.shap_data, pdp, pdp_settings, output_paths
            ),
            "business_explanations": build_business_explanations(
                result=shap,
                threshold=data.shap_data.threshold,
                lime_explanations=lime,
            ),
        }
        model = payloads["lime_metadata"]["model"]
        matching_hashes = [
            digest for path, digest in protected_hashes.items()
            if path.name == model["artifact_path"]
        ]
        if matching_hashes != [model["artifact_sha256"]]:
            raise RuntimeError("Protected model fingerprint mismatch")
        common_root = Path(os.path.commonpath([
            str(path.parent.absolute()) for path in output_paths.values()
        ]))
        common_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".explanation_stage_", dir=common_root) as directory:
            staging_root = Path(directory)
            staged_paths = get_explanation_paths(staging_root)
            for key, table in tables.items():
                save_explanation_csv(table, staged_paths[key])
            for key, payload in payloads.items():
                save_explanation_json(payload, staged_paths[key])
            staged_paths["pdp_plot"].parent.mkdir(parents=True, exist_ok=True)
            plot_partial_dependence(pdp, staged_paths["pdp_plot"])
            verify_saved_explanations(staged_paths, tables, payloads)
            if set(staged_paths.values()) != {
                path for path in staging_root.rglob("*") if path.is_file()
            }:
                raise RuntimeError("Unexpected staging inventory")
            published = publish_explanation_artifacts(
                staged_paths, output_paths, protected_hashes
            )
        summary = {
            "model_name": model["model_name"],
            "experiment_id": model["experiment_id"],
            "evaluation_partition": "validation",
            "training_customer_count": len(data.training_customer_ids),
            "validation_customer_count": len(shap.customer_ids),
            "representative_customers": [
                {"risk_type": risk, "customer_id": customer}
                for risk, customer in representatives
            ],
            "table_rows": {key: len(table) for key, table in tables.items()},
            "business_customer_count": payloads["business_explanations"]["customer_count"],
            "artifact_count": len(published),
            "protected_file_count": len(protected_hashes),
            "model_retrained": False,
            "independent_test_evaluated": False,
            "execution_seconds": perf_counter() - started,
            "artifacts": {key: str(path) for key, path in published.items()},
        }
        logger.info("Explanation pipeline completed in %.3f seconds", summary["execution_seconds"])
        return summary
    finally:
        verify_file_integrity(protected_hashes)


def main() -> None:
    """Execute official artifact generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    print(json.dumps(run_explanation_pipeline(), indent=4, allow_nan=False))


if __name__ == "__main__":
    main()
