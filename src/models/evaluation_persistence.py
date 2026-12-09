
"""Persist and verify classical model evaluation artifacts."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.utils.logger import get_logger


logger = get_logger(__name__)


def validate_destination(
    path: Path,
    expected_suffix: str,
) -> None:
    """Validate an evaluation artifact destination."""

    if path.suffix.lower() != expected_suffix:
        raise ValueError(
            f"Expected {expected_suffix} destination: {path}"
        )

    if path.is_symlink():
        raise ValueError(
            "Symbolic link destinations are not supported"
        )

    if path.exists() and not path.is_file():
        raise ValueError(
            f"Destination is not a file: {path}"
        )


@contextmanager
def temporary_destination(
    path: Path,
) -> Iterator[Path]:
    """Replace the destination after a verified write."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}_",
        suffix=path.suffix,
        delete=False,
    ) as temporary:

        temporary_path = Path(temporary.name)

    try:
        yield temporary_path

        if temporary_path.stat().st_size == 0:
            raise RuntimeError(
                "Temporary artifact is empty"
            )

        os.replace(
            temporary_path,
            path,
        )

    finally:
        temporary_path.unlink(
            missing_ok=True,
        )


def save_evaluation_csv(
    dataframe: pd.DataFrame,
    path: Path,
) -> Path:
    """Save evaluation records with CSV read-back verification."""

    validate_destination(
        path,
        ".csv",
    )

    if dataframe.empty:
        raise ValueError(
            "Cannot save an empty evaluation dataframe"
        )

    if dataframe.columns.duplicated().any():
        raise ValueError(
            "Duplicate evaluation columns"
        )

    if dataframe.isna().any().any():
        raise ValueError(
            "Evaluation dataframe contains missing values"
        )

    numeric = dataframe.select_dtypes(
        include=[np.number]
    )

    if not np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Evaluation dataframe contains non-finite values"
        )

    string_columns = {
        column: str
        for column in dataframe.columns
        if (
            pd.api.types.is_object_dtype(
                dataframe[column]
            )
            or pd.api.types.is_string_dtype(
                dataframe[column]
            )
        )
    }

    with temporary_destination(path) as temporary:

        dataframe.to_csv(
            temporary,
            index=False,
            encoding="utf-8",
        )

        restored = pd.read_csv(
            temporary,
            dtype=string_columns,
            keep_default_na=False,
            float_precision="round_trip",
            encoding="utf-8",
        )

        pd.testing.assert_frame_equal(
            dataframe.reset_index(drop=True),
            restored,
            check_dtype=False,
            check_exact=False,
            rtol=1e-9,
            atol=1e-10,
        )

    logger.info(
        "Saved evaluation CSV: %s | rows=%d",
        path,
        len(dataframe),
    )

    return path


def save_evaluation_json(
    metadata: dict[str, Any],
    path: Path,
) -> Path:
    """Save strictly JSON-compatible evaluation metadata."""

    validate_destination(
        path,
        ".json",
    )

    if not isinstance(metadata, dict) or not metadata:
        raise ValueError(
            "Evaluation metadata must be a non-empty dictionary"
        )

    serialized = json.dumps(
        metadata,
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )

    with temporary_destination(path) as temporary:

        temporary.write_text(
            serialized + "\n",
            encoding="utf-8",
        )

        restored = json.loads(
            temporary.read_text(
                encoding="utf-8"
            )
        )

        if restored != metadata:
            raise RuntimeError(
                "Restored evaluation metadata does not match"
            )

    logger.info(
        "Saved evaluation JSON: %s",
        path,
    )

    return path


def save_evaluation_figure(
    figure: Figure,
    path: Path,
    dpi: int = 200,
) -> Path:
    """Save a PNG evaluation figure and verify readability."""

    validate_destination(
        path,
        ".png",
    )

    if not isinstance(figure, Figure):
        raise TypeError(
            "Expected a Matplotlib Figure"
        )

    if not figure.axes:
        raise ValueError(
            "Cannot save an empty evaluation figure"
        )

    if (
        isinstance(dpi, bool)
        or not isinstance(dpi, int)
        or dpi <= 0
    ):
        raise ValueError(
            "Figure DPI must be a positive integer"
        )

    with temporary_destination(path) as temporary:

        figure.savefig(
            temporary,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )

        with temporary.open("rb") as stream:

            signature = stream.read(8)

        if signature != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError(
                "Invalid PNG signature"
            )

        image = mpimg.imread(
            temporary,
            format="png",
        )

        if (
            image.ndim not in (2, 3)
            or image.size == 0
            or not np.isfinite(image).all()
        ):
            raise RuntimeError(
                "Invalid evaluation figure contents"
            )

    logger.info(
        "Saved evaluation figure: %s | bytes=%d",
        path,
        path.stat().st_size,
    )

    return path
