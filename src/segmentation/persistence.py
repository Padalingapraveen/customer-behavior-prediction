"""Persist and verify customer segmentation artifacts."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_model(
    pipeline: Pipeline,
    path: Path,
    X: pd.DataFrame,
) -> Pipeline:
    """Save a fitted pipeline and verify restored predictions."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with threadpool_limits(limits=1):
        expected = pipeline.predict(X)

    joblib.dump(pipeline, path)

    restored = joblib.load(path)

    with threadpool_limits(limits=1):
        actual = restored.predict(X)

    if not np.array_equal(expected, actual):
        raise RuntimeError(
            "Restored model predictions do not match"
        )

    logger.info(
        "Saved and verified model: %s",
        path,
    )

    return restored


def save_selected_model(
    pipeline: Pipeline,
    segment_names: dict[int, str],
    metadata: dict[str, Any],
    path: Path,
    X: pd.DataFrame,
) -> dict[str, Any]:
    """Save the selected model with its business segment mapping."""

    with threadpool_limits(limits=1):
        labels = pipeline.predict(X)

    if set(np.unique(labels)) != set(segment_names):
        raise ValueError(
            "Segment names do not match model predictions"
        )

    artifact = {
        "pipeline": pipeline,
        "segment_names": segment_names.copy(),
        "feature_columns": X.columns.tolist(),
        "metadata": metadata.copy(),
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(artifact, path)

    restored = joblib.load(path)

    with threadpool_limits(limits=1):
        restored_labels = restored[
            "pipeline"
        ].predict(X)

    if not np.array_equal(
        labels,
        restored_labels,
    ):
        raise RuntimeError(
            "Selected model predictions do not match"
        )

    if restored["segment_names"] != segment_names:
        raise RuntimeError(
            "Restored segment mapping does not match"
        )

    if restored["feature_columns"] != X.columns.tolist():
        raise RuntimeError(
            "Restored feature columns do not match"
        )

    if restored["metadata"] != metadata:
        raise RuntimeError(
            "Restored metadata does not match"
        )

    logger.info(
        "Saved and verified selected model: %s",
        path,
    )

    return restored


def save_dataframe(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:
    """Save a CSV result and verify its restored contents."""

    if dataframe.empty:
        raise ValueError(
            "Cannot save an empty dataframe"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        path,
        index=False,
    )

    date_columns = [
        column
        for column in dataframe.columns
        if pd.api.types.is_datetime64_any_dtype(
            dataframe[column]
        )
    ]

    restored = pd.read_csv(
        path,
        parse_dates=date_columns,
        float_precision="round_trip",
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
        "Saved and verified CSV: %s | rows=%d",
        path,
        len(dataframe),
    )