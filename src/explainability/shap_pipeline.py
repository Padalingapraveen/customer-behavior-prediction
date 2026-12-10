
"""Generate, verify and publish official SHAP explanation artifacts."""

import json
import logging
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from src.explainability.shap_dataset import (
    load_shap_prepared_data,
)
from src.explainability.shap_engine import (
    calculate_shap_explanations,
    ShapExplanationResult,
)
from src.explainability.shap_global import (
    calculate_global_importance,
    plot_shap_summary,
    plot_shap_importance,
)
from src.explainability.shap_customers import (
    select_representative_customers,
)
from src.explainability.shap_local import (
    build_local_explanations,
    validate_local_table,
    save_representative_force_plots,
)
from src.explainability.shap_metadata import (
    build_shap_metadata,
)
from src.explainability.shap_persistence import (
    get_shap_paths,
    validate_shap_paths,
    save_shap_csv,
    save_shap_json,
    verify_shap_artifacts,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.utils.config import (
    load_config,
    get_project_path,
)


logger = logging.getLogger(__name__)


def get_shap_protected_paths() -> list[Path]:
    """Collect historical artifacts and the dataset split manifest."""

    config = load_config()

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    )

    processed_root = get_project_path(
        config["paths"]["processed_data"]
    )

    manifest = (
        processed_root
        / config["modeling"]["output"]["split_manifest"]
    )

    if not artifact_root.is_dir():
        raise FileNotFoundError(artifact_root)

    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    paths = {
        path.resolve()
        for path in artifact_root.rglob("*")
        if path.is_file()
    }

    paths.add(manifest.resolve())

    return sorted(paths)


def validate_publication_destinations(
    paths: dict[str, Path],
) -> None:
    """Reject existing or unsafe publication destinations."""

    validate_shap_paths(paths)

    for path in paths.values():

        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"SHAP artifact already exists: {path}"
            )

        for parent in path.parents:

            if parent.is_symlink():
                raise ValueError(
                    f"Symbolic link parent: {parent}"
                )

            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(parent)


def verify_saved_shap_tables(
    paths: dict[str, Path],
    tables: dict[str, pd.DataFrame],
    metadata: dict[str, Any],
    result: ShapExplanationResult,
) -> None:
    """Restore saved tables and verify their numerical consistency."""

    expected_keys = {
        "global_importance",
        "representative_customers",
        "customer_values",
    }

    if set(tables) != expected_keys:
        raise ValueError("Invalid SHAP table collection")

    verify_shap_artifacts(paths)

    for key, original in tables.items():

        restored = pd.read_csv(
            paths[key],
            float_precision="round_trip",
        )

        pd.testing.assert_frame_equal(
            original.reset_index(drop=True),
            restored,
            check_dtype=True,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )

        logger.info(
            "Verified restored SHAP table: %s",
            key,
        )

    restored_local = pd.read_csv(
        paths["customer_values"],
        float_precision="round_trip",
    )

    validate_local_table(
        restored_local,
        result,
        result.customer_ids,
    )

    restored_metadata = json.loads(
        paths["metadata"].read_text(
            encoding="utf-8"
        )
    )

    if restored_metadata != metadata:
        raise RuntimeError(
            "Restored SHAP metadata mismatch"
        )

    if metadata["artifacts"] != {
        key: path.name
        for key, path in paths.items()
    }:
        raise RuntimeError(
            "SHAP metadata artifact mapping mismatch"
        )

    logger.info(
        "All saved SHAP tables and metadata verified"
    )


def publish_shap_artifacts(
    staged_paths: dict[str, Path],
    output_paths: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> dict[str, Path]:
    """Publish verified artifacts without replacing existing files."""

    verify_shap_artifacts(staged_paths)

    validate_publication_destinations(
        output_paths
    )

    verify_file_integrity(
        protected_hashes
    )

    staged_hashes = calculate_file_hashes(
        list(staged_paths.values())
    )

    protected_destinations = {
        path.resolve()
        for path in protected_hashes
    }

    for key, path in output_paths.items():

        if path.resolve() in protected_destinations:
            raise ValueError(
                "Destination overlaps protected artifact"
            )

        if path.name != staged_paths[key].name:
            raise ValueError(
                f"Artifact filename mismatch: {key}"
            )

    published = {}

    try:

        for key, destination in output_paths.items():

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            os.link(
                staged_paths[key],
                destination,
            )

            published[key] = destination

        verify_shap_artifacts(
            published
        )

        published_hashes = calculate_file_hashes(
            list(published.values())
        )

        for key in published:

            if (
                published_hashes[published[key]]
                != staged_hashes[staged_paths[key]]
            ):
                raise RuntimeError(
                    f"Published artifact hash mismatch: {key}"
                )

        verify_file_integrity(
            protected_hashes
        )

    except BaseException:

        for path in reversed(
            list(published.values())
        ):

            path.unlink(missing_ok=True)

        logger.exception(
            "SHAP publication failed; "
            "newly published files rolled back"
        )

        raise

    logger.info(
        "Published %d verified SHAP artifacts",
        len(published),
    )

    return published


def run_shap_pipeline(
    output_directory: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete validation-only SHAP pipeline."""

    started = perf_counter()

    output_paths = get_shap_paths(
        output_directory
    )

    validate_publication_destinations(
        output_paths
    )

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    logger.info(
        "Starting SHAP pipeline with %d protected files",
        len(protected_hashes),
    )

    try:

        data = load_shap_prepared_data()

        result = calculate_shap_explanations(
            data
        )

        importance = calculate_global_importance(
            result
        )

        customers = select_representative_customers(
            result,
            data.threshold,
        )

        local_values = build_local_explanations(
            result
        )

        tables = {
            "global_importance": importance,
            "representative_customers": customers,
            "customer_values": local_values,
        }

        output_root = output_paths[
            "metadata"
        ].parent

        output_root.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with TemporaryDirectory(
            prefix=".shap_stage_",
            dir=output_root.parent,
        ) as directory:

            staging_root = Path(directory)

            staged_paths = get_shap_paths(
                staging_root
            )

            for key, frame in tables.items():

                save_shap_csv(
                    frame,
                    staged_paths[key],
                )

            plot_shap_summary(
                result,
                staged_paths["summary_plot"],
            )

            plot_shap_importance(
                result,
                staged_paths["importance_plot"],
            )

            force_paths = (
                save_representative_force_plots(
                    result,
                    data.threshold,
                    staging_root,
                )
            )

            expected_force_keys = {
                "low_risk",
                "high_risk",
                "borderline",
            }

            if set(force_paths) != expected_force_keys:
                raise RuntimeError(
                    "Incomplete force plot collection"
                )

            for risk_type, path in force_paths.items():

                expected = staged_paths[
                    f"{risk_type}_force_plot"
                ]

                if path != expected:
                    raise RuntimeError(
                        "Force plot destination mismatch"
                    )

            metadata = build_shap_metadata(
                data,
                result,
                importance,
                customers,
                output_paths,
            )

            save_shap_json(
                metadata,
                staged_paths["metadata"],
            )

            verify_saved_shap_tables(
                staged_paths,
                tables,
                metadata,
                result,
            )

            if set(staging_root.iterdir()) != set(
                staged_paths.values()
            ):
                raise RuntimeError(
                    "Unexpected staging directory contents"
                )

            published = publish_shap_artifacts(
                staged_paths,
                output_paths,
                protected_hashes,
            )

        elapsed = perf_counter() - started

        summary = {
            "model_name": data.selection["model_name"],
            "experiment_id": data.selection["experiment_id"],
            "evaluation_partition": "validation",
            "customer_count": len(result.customer_ids),
            "feature_count": len(result.feature_names),
            "local_record_count": len(local_values),
            "artifact_count": len(published),
            "protected_file_count": len(protected_hashes),
            "max_additivity_error": (
                result.max_additivity_error
            ),
            "max_probability_error": (
                result.max_probability_error
            ),
            "execution_seconds": elapsed,
            "model_retrained": False,
            "independent_test_evaluated": False,
            "artifacts": {
                key: str(path)
                for key, path in published.items()
            },
        }

        logger.info(
            "SHAP pipeline completed in %.3f seconds",
            elapsed,
        )

        return summary

    finally:

        verify_file_integrity(
            protected_hashes
        )


def main() -> None:
    """Execute the official SHAP artifact pipeline."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    summary = run_shap_pipeline()

    print(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
