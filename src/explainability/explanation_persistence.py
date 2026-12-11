"""Persist Day 15 explainability artifacts."""

import csv
import logging
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.lime_comparison import (
    CustomerExplanationComparison,
)
from src.explainability.lime_engine import (
    LimeCustomerExplanation,
)
from src.explainability.shap_persistence import (
    save_shap_json,
    validate_new_destination,
    verify_shap_artifact,
)
from src.models.evaluation_pipeline import (
    validate_output_name,
)
from src.utils.config import (
    get_project_path,
    load_config,
)


logger = logging.getLogger(__name__)


ARTIFACT_SCHEMA = {
    "lime_explanations": (
        "lime", "explanations", ".csv"
    ),
    "lime_comparison": (
        "lime", "comparison", ".csv"
    ),
    "lime_metadata": (
        "lime", "metadata", ".json"
    ),
    "pdp_values": (
        "pdp", "values", ".csv"
    ),
    "pdp_plot": (
        "pdp", "plot", ".png"
    ),
    "pdp_metadata": (
        "pdp", "metadata", ".json"
    ),
    "business_explanations": (
        "business", "explanations", ".json"
    ),
}


LIME_COLUMNS = (
    "customer_id",
    "risk_type",
    "row_index",
    "churn_probability",
    "predicted_class",
    "threshold",
    "local_prediction",
    "local_predicted_class",
    "classification_agreement",
    "intercept",
    "fidelity_r2",
    "approximation_error",
    "reconstruction_error",
    "num_samples",
    "rank",
    "feature_index",
    "feature_name",
    "feature_value",
    "rule",
    "weight",
    "direction",
)


COMPARISON_COLUMNS = (
    "customer_id",
    "risk_type",
    "churn_probability",
    "top_k",
    "shap_feature_count",
    "lime_feature_count",
    "overlap_count",
    "overlap_percentage",
    "jaccard_similarity",
    "comparable_direction_count",
    "matching_direction_count",
    "direction_agreement_percentage",
    "rank_correlation",
    "shap_dominant_feature",
    "lime_dominant_feature",
    "dominant_feature_agreement",
    "lime_fidelity_r2",
    "lime_approximation_error",
    "lime_classification_agreement",
    "feature_name",
    "shap_rank",
    "lime_rank",
    "shap_value",
    "lime_weight",
    "membership",
    "direction_agreement",
)


OPTIONAL_COMPARISON_COLUMNS = (
    "direction_agreement_percentage",
    "rank_correlation",
    "shap_rank",
    "lime_rank",
    "shap_value",
    "lime_weight",
    "direction_agreement",
)


def get_explanation_paths(
    output_directory: Path | None = None,
) -> dict[str, Path]:
    """Resolve all seven configured artifact destinations."""

    config = load_config()

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    )

    paths = {}

    for key, (
        section,
        filename_key,
        suffix,
    ) in ARTIFACT_SCHEMA.items():

        output = config["explainability"][
            section
        ]["output"]

        directory = output["directory"]

        if not isinstance(directory, str):
            raise ValueError(
                "Invalid explanation directory"
            )

        parts = directory.split("/")

        for part in parts:

            validate_output_name(part)

        filename = validate_output_name(
            output[filename_key],
            suffix,
        )

        if output_directory is None:

            root = artifact_root.joinpath(*parts)

        else:

            root = Path(output_directory) / section

        paths[key] = root / filename

    validate_explanation_paths(paths)

    return paths


def validate_explanation_paths(
    paths: dict[str, Path],
) -> None:
    """Validate artifact keys, extensions and destinations."""

    if set(paths) != set(ARTIFACT_SCHEMA):

        raise ValueError(
            "Invalid explanation artifact keys"
        )

    resolved = []

    section_parents: dict[str, set[Path]] = {}

    for key, path in paths.items():

        if not isinstance(path, Path):

            raise TypeError(
                "Expected artifact Path"
            )

        section, _, suffix = ARTIFACT_SCHEMA[key]

        if path.suffix.lower() != suffix:

            raise ValueError(
                f"Invalid artifact extension: {key}"
            )

        if path.is_symlink():

            raise ValueError(
                f"Symbolic link destination: {path}"
            )

        for parent in path.parents:

            if parent.is_symlink():

                raise ValueError(
                    f"Symbolic link parent: {parent}"
                )

            if parent.exists() and not parent.is_dir():

                raise ValueError(
                    f"Invalid parent directory: {parent}"
                )

        destination = path.resolve()

        resolved.append(destination)

        section_parents.setdefault(
            section,
            set(),
        ).add(destination.parent)

    if len(set(resolved)) != len(resolved):

        raise ValueError(
            "Duplicate explanation destinations"
        )

    if any(
        len(parents) != 1
        for parents in section_parents.values()
    ):

        raise ValueError(
            "Artifacts within a section must share a directory"
        )

    parents = {
        next(iter(values))
        for values in section_parents.values()
    }

    if len(parents) != len(section_parents):

        raise ValueError(
            "Explanation sections must use separate directories"
        )


def validate_explanation_destinations(
    paths: dict[str, Path],
) -> None:
    """Reject existing artifacts before publication."""

    validate_explanation_paths(paths)

    for path in paths.values():

        if path.exists() or path.is_symlink():

            raise FileExistsError(path)


def validate_explanation_table(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    key_columns: tuple[str, ...],
    optional_columns: tuple[str, ...] = (),
) -> None:
    """Validate a structured explanation table."""

    if not isinstance(frame, pd.DataFrame):

        raise TypeError(
            "Expected a pandas DataFrame"
        )

    if frame.empty:

        raise ValueError(
            "Explanation table cannot be empty"
        )

    if tuple(frame.columns) != columns:

        raise ValueError(
            "Explanation table schema mismatch"
        )

    if frame.duplicated(
        subset=list(key_columns)
    ).any():

        raise ValueError(
            "Duplicate explanation records"
        )

    for column in columns:

        optional = column in optional_columns

        for value in frame[column]:

            if pd.isna(value):

                raise ValueError(
                    f"Unexpected missing value: {column}"
                )

            if isinstance(value, str):

                if not value.strip() and not optional:

                    raise ValueError(
                        f"Empty required field: {column}"
                    )

            elif isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):

                if not np.isfinite(value):

                    raise ValueError(
                        f"Non-finite value: {column}"
                    )

            elif not isinstance(
                value,
                (bool, np.bool_),
            ):

                raise TypeError(
                    f"Unsupported field type: {column}"
                )


def build_lime_table(
    results: tuple[LimeCustomerExplanation, ...],
) -> pd.DataFrame:
    """Flatten customer LIME explanations into CSV records."""

    if not results:

        raise ValueError(
            "No LIME explanations supplied"
        )

    customer_ids = set()

    records = []

    for result in results:

        if not isinstance(
            result,
            LimeCustomerExplanation,
        ):

            raise TypeError(
                "Invalid LIME explanation type"
            )

        if result.customer_id in customer_ids:

            raise ValueError(
                "Duplicate LIME customer"
            )

        customer_ids.add(result.customer_id)

        customer = asdict(result)

        customer.pop("contributions")

        if not result.contributions:

            raise ValueError(
                "Missing LIME feature contributions"
            )

        for expected_rank, contribution in enumerate(
            result.contributions,
            start=1,
        ):

            if contribution.rank != expected_rank:

                raise ValueError(
                    "Invalid LIME contribution rank"
                )

            records.append(
                {
                    **customer,
                    **asdict(contribution),
                }
            )

    frame = pd.DataFrame(
        records,
        columns=LIME_COLUMNS,
    )

    validate_explanation_table(
        frame,
        LIME_COLUMNS,
        ("customer_id", "feature_name"),
    )

    logger.info(
        "Built LIME table: customers=%d rows=%d",
        len(customer_ids),
        len(frame),
    )

    return frame


def build_comparison_table(
    results: tuple[CustomerExplanationComparison, ...],
) -> pd.DataFrame:
    """Flatten SHAP-LIME comparisons without inventing values."""

    if not results:

        raise ValueError(
            "No explanation comparisons supplied"
        )

    records = []

    customer_ids = set()

    for result in results:

        if not isinstance(
            result,
            CustomerExplanationComparison,
        ):

            raise TypeError(
                "Invalid comparison result type"
            )

        if result.customer_id in customer_ids:

            raise ValueError(
                "Duplicate comparison customer"
            )

        customer_ids.add(result.customer_id)

        customer = asdict(result)

        customer.pop("features")

        if not result.features:

            raise ValueError(
                "Missing feature comparisons"
            )

        for feature in result.features:

            if feature.membership not in {
                "shared",
                "shap_only",
                "lime_only",
            }:

                raise ValueError(
                    "Invalid comparison membership"
                )

            shap_present = (
                feature.shap_rank is not None
                and feature.shap_value is not None
            )

            lime_present = (
                feature.lime_rank is not None
                and feature.lime_weight is not None
            )

            if (
                (feature.shap_rank is None)
                != (feature.shap_value is None)
            ):

                raise ValueError(
                    "Incomplete SHAP feature evidence"
                )

            if (
                (feature.lime_rank is None)
                != (feature.lime_weight is None)
            ):

                raise ValueError(
                    "Incomplete LIME feature evidence"
                )

            expected = {
                "shared": (True, True),
                "shap_only": (True, False),
                "lime_only": (False, True),
            }[feature.membership]

            if (
                shap_present,
                lime_present,
            ) != expected:

                raise ValueError(
                    "Comparison membership mismatch"
                )

            if (
                feature.membership != "shared"
                and feature.direction_agreement is not None
            ):

                raise ValueError(
                    "Invalid direction agreement"
                )

            record = {
                **customer,
                **asdict(feature),
            }

            for column in OPTIONAL_COMPARISON_COLUMNS:

                if record[column] is None:

                    record[column] = ""

            records.append(record)

    frame = pd.DataFrame(
        records,
        columns=COMPARISON_COLUMNS,
    )

    validate_explanation_table(
        frame,
        COMPARISON_COLUMNS,
        ("customer_id", "feature_name"),
        OPTIONAL_COMPARISON_COLUMNS,
    )

    logger.info(
        "Built comparison table: customers=%d rows=%d",
        len(customer_ids),
        len(frame),
    )

    return frame


def csv_field(value: Any) -> str:
    """Encode a supported scalar without losing its meaning."""

    if isinstance(value, str):
        return value

    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Non-finite CSV value")
        return repr(float(value))

    raise ValueError(f"Unsupported or missing CSV value: {value!r}")


def save_explanation_csv(
    frame: pd.DataFrame,
    path: Path,
) -> Path:
    """Verify scalar serialization before exclusive CSV publication."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if frame.empty:
        raise ValueError("Cannot save an empty explanation table")

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate CSV columns")

    if any(
        not isinstance(column, str) or not column.strip()
        for column in frame.columns
    ):
        raise ValueError("Invalid CSV column name")

    expected = [
        [csv_field(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]

    path = Path(path)

    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Symbolic link parent: {parent}")

    path = validate_new_destination(path, ".csv")

    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name

        with temporary.open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(frame.columns)
            writer.writerows(expected)

        with temporary.open(
            encoding="utf-8", newline=""
        ) as stream:
            restored = list(csv.reader(stream, strict=True))

        if restored != [list(frame.columns), *expected]:
            raise RuntimeError("CSV round-trip verification failed")

        verify_shap_artifact(temporary)

        os.link(temporary, path)

    logger.info(
        "Saved explanation CSV: %s | rows=%d",
        path,
        len(frame),
    )

    return path


def save_explanation_json(
    payload: dict[str, Any],
    path: Path,
) -> Path:
    """Save and verify a new explanation JSON artifact."""

    if not isinstance(payload, dict) or not payload:

        raise ValueError(
            "Expected a nonempty JSON dictionary"
        )

    destination = save_shap_json(
        payload,
        path,
    )

    verify_shap_artifact(destination)

    return destination


def verify_explanation_artifacts(
    paths: dict[str, Path],
) -> None:
    """Verify the seven required explanation artifacts."""

    validate_explanation_paths(paths)

    for path in paths.values():

        verify_shap_artifact(path)

    logger.info(
        "Verified %d explanation artifacts",
        len(paths),
    )
