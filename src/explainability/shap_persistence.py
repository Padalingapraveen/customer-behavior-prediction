
"""Persist and validate SHAP explanation artifacts."""

import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from src.models.evaluation_persistence import (
    save_evaluation_csv,
    save_evaluation_json,
)
from src.models.evaluation_pipeline import (
    validate_output_name,
)
from src.utils.config import load_config, get_project_path


logger = logging.getLogger(__name__)


ARTIFACT_SUFFIXES = {
    "metadata": ".json",
    "global_importance": ".csv",
    "summary_plot": ".png",
    "importance_plot": ".png",
    "customer_values": ".csv",
    "representative_customers": ".csv",
    "low_risk_force_plot": ".html",
    "high_risk_force_plot": ".html",
    "borderline_force_plot": ".html",
}


def get_shap_paths(
    output_directory: Path | None = None,
) -> dict[str, Path]:
    """Resolve all configured SHAP artifact destinations."""

    config = load_config()

    output = config["explainability"]["shap"]["output"]

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    )

    directory = output["directory"]

    if not isinstance(directory, str):
        raise ValueError("Invalid SHAP output directory")

    parts = directory.split("/")

    for part in parts:
        validate_output_name(part)

    root = (
        Path(output_directory)
        if output_directory is not None
        else artifact_root.joinpath(*parts)
    )

    paths = {
        key: root / validate_output_name(
            output[key],
            suffix,
        )
        for key, suffix in ARTIFACT_SUFFIXES.items()
    }

    validate_shap_paths(paths)

    return paths


def validate_shap_paths(
    paths: dict[str, Path],
) -> None:
    """Validate the complete SHAP artifact path schema."""

    if set(paths) != set(ARTIFACT_SUFFIXES):
        raise ValueError("Invalid SHAP artifact keys")

    resolved = []

    for key, path in paths.items():

        if not isinstance(path, Path):
            raise TypeError("Expected artifact Path")

        if path.suffix.lower() != ARTIFACT_SUFFIXES[key]:
            raise ValueError(
                f"Invalid artifact extension: {key}"
            )

        if path.is_symlink():
            raise ValueError(
                f"Symbolic link destination: {path}"
            )

        resolved.append(path.resolve())

    if len(set(resolved)) != len(resolved):
        raise ValueError("Duplicate SHAP destinations")

    if len({path.parent for path in resolved}) != 1:
        raise ValueError(
            "SHAP artifacts must share one directory"
        )


def validate_new_destination(
    path: Path,
    suffix: str,
) -> Path:
    """Prevent accidental replacement of existing artifacts."""

    path = Path(path)

    if path.suffix.lower() != suffix:
        raise ValueError("Invalid destination extension")

    if path.exists() or path.is_symlink():
        raise FileExistsError(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def save_shap_csv(
    dataframe: pd.DataFrame,
    path: Path,
) -> Path:
    """Save and verify a new SHAP CSV artifact."""

    path = validate_new_destination(path, ".csv")

    with TemporaryDirectory(
        dir=path.parent
    ) as directory:

        temporary = Path(directory) / path.name

        save_evaluation_csv(
            dataframe,
            temporary,
        )

        os.link(temporary, path)

    logger.info(
        "Saved SHAP CSV: %s | rows=%d",
        path,
        len(dataframe),
    )

    return path


def save_shap_json(
    metadata: dict[str, Any],
    path: Path,
) -> Path:
    """Save and verify new SHAP metadata."""

    path = validate_new_destination(path, ".json")

    with TemporaryDirectory(
        dir=path.parent
    ) as directory:

        temporary = Path(directory) / path.name

        save_evaluation_json(
            metadata,
            temporary,
        )

        os.link(temporary, path)

    logger.info("Saved SHAP metadata: %s", path)

    return path


def verify_shap_artifact(
    path: Path,
) -> None:
    """Validate a generated SHAP artifact."""

    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size == 0
    ):
        raise RuntimeError(
            f"Missing or invalid artifact: {path}"
        )

    suffix = path.suffix.lower()

    if suffix == ".png":

        with path.open("rb") as stream:

            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError("Invalid PNG signature")

        image = mpimg.imread(path)

        if (
            image.ndim not in (2, 3)
            or image.size == 0
            or not np.isfinite(image).all()
            or float(image.std()) == 0
        ):
            raise RuntimeError("Invalid PNG contents")

    elif suffix == ".html":

        content = path.read_text(encoding="utf-8")

        if (
            "<html" not in content.lower()
            or "</html>" not in content.lower()
            or "<script" not in content.lower()
            or "SHAP" not in content
        ):
            raise RuntimeError("Invalid SHAP HTML")

    elif suffix == ".csv":

        frame = pd.read_csv(
            path,
            keep_default_na=False,
            float_precision="round_trip",
        )

        if frame.empty:
            raise RuntimeError("Empty SHAP CSV")

        numeric = frame.select_dtypes(
            include="number"
        )

        if not np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all():
            raise RuntimeError("Invalid SHAP CSV values")

    elif suffix == ".json":

        import json

        def reject_constant(value: str) -> None:
            """Reject nonstandard JSON numerical constants."""

            raise ValueError(
                f"Invalid JSON constant: {value}"
            )

        metadata = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
        )

        if not isinstance(metadata, dict) or not metadata:
            raise RuntimeError("Invalid SHAP metadata")

    else:

        raise ValueError(
            f"Unsupported artifact extension: {suffix}"
        )


def verify_shap_artifacts(
    paths: dict[str, Path],
) -> None:
    """Verify all nine required SHAP artifacts."""

    validate_shap_paths(paths)

    for path in paths.values():
        verify_shap_artifact(path)

    logger.info(
        "Verified %d SHAP artifacts",
        len(paths),
    )
