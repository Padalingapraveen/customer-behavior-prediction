"""Tests for segmentation artifact persistence."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.segmentation.dataset import (
    get_segmentation_columns,
)
from src.segmentation.kmeans_model import (
    build_kmeans_pipeline,
)
from src.segmentation.persistence import (
    save_dataframe,
    save_model,
    save_selected_model,
)


@pytest.fixture
def customer_inputs() -> pd.DataFrame:
    """Create representative clustering inputs."""

    rng = np.random.default_rng(42)

    groups = [
        rng.normal(
            loc=center,
            scale=center * 0.02,
            size=(20, 8),
        )
        for center in [
            10.0,
            100.0,
            1000.0,
        ]
    ]

    return pd.DataFrame(
        np.vstack(groups),
        columns=get_segmentation_columns(),
    )


@pytest.fixture
def fitted_pipeline(
    customer_inputs: pd.DataFrame,
) -> Pipeline:
    """Create a fitted segmentation pipeline."""

    pipeline = build_kmeans_pipeline(3)

    with threadpool_limits(limits=1):
        pipeline.fit(customer_inputs)

    return pipeline


@pytest.fixture
def segment_names(
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
) -> dict[int, str]:
    """Create names for observed cluster identifiers."""

    labels = fitted_pipeline.predict(
        customer_inputs
    )

    return {
        int(label): f"Segment {label}"
        for label in np.unique(labels)
    }


def test_save_model(
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
) -> None:
    """Verify fitted pipeline persistence."""

    path = tmp_path / "model.joblib"

    restored = save_model(
        fitted_pipeline,
        path,
        customer_inputs,
    )

    assert path.exists()

    assert path.stat().st_size > 0

    np.testing.assert_array_equal(
        fitted_pipeline.predict(customer_inputs),
        restored.predict(customer_inputs),
    )


def test_create_model_directory(
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
) -> None:
    """Verify missing output directories are created."""

    path = (
        tmp_path
        / "models"
        / "segmentation"
        / "model.joblib"
    )

    save_model(
        fitted_pipeline,
        path,
        customer_inputs,
    )

    assert path.exists()


def test_save_selected_model(
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
    segment_names: dict[int, str],
) -> None:
    """Verify selected model artifact structure."""

    path = tmp_path / "selected.joblib"

    metadata = {
        "algorithm": "kmeans",
        "n_clusters": 3,
    }

    result = save_selected_model(
        fitted_pipeline,
        segment_names,
        metadata,
        path,
        customer_inputs,
    )

    assert path.exists()

    assert set(result) == {
        "pipeline",
        "segment_names",
        "feature_columns",
        "metadata",
    }

    assert result["segment_names"] == segment_names

    assert result["metadata"] == metadata

    assert result["feature_columns"] == (
        customer_inputs.columns.tolist()
    )


def test_selected_model_predictions(
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
    segment_names: dict[int, str],
) -> None:
    """Verify predictions from a reloaded selected model."""

    path = tmp_path / "selected.joblib"

    save_selected_model(
        fitted_pipeline,
        segment_names,
        {"algorithm": "kmeans"},
        path,
        customer_inputs,
    )

    restored = joblib.load(path)

    np.testing.assert_array_equal(
        fitted_pipeline.predict(customer_inputs),
        restored["pipeline"].predict(
            customer_inputs
        ),
    )


def test_invalid_segment_mapping(
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
    segment_names: dict[int, str],
) -> None:
    """Reject incomplete business segment mappings."""

    segment_names.pop(
        next(iter(segment_names))
    )

    path = tmp_path / "invalid.joblib"

    with pytest.raises(
        ValueError,
        match="do not match model predictions",
    ):
        save_selected_model(
            fitted_pipeline,
            segment_names,
            {},
            path,
            customer_inputs,
        )

    assert not path.exists()


def test_save_dataframe(
    tmp_path: Path,
) -> None:
    """Verify CSV persistence."""

    dataframe = pd.DataFrame({
        "customer_id": [10001, 10002],
        "cluster_id": [0, 1],
        "segment_name": [
            "Segment A",
            "Segment B",
        ],
        "revenue": [150.75, 300.25],
    })

    path = tmp_path / "assignments.csv"

    save_dataframe(dataframe, path)

    restored = pd.read_csv(path)

    pd.testing.assert_frame_equal(
        dataframe,
        restored,
    )


def test_save_datetime_dataframe(
    tmp_path: Path,
) -> None:
    """Verify prediction dates survive CSV persistence."""

    dataframe = pd.DataFrame({
        "customer_id": [10001, 10002],
        "prediction_date": pd.to_datetime([
            "2011-09-01",
            "2011-09-01",
        ]),
    })

    path = tmp_path / "dates.csv"

    save_dataframe(dataframe, path)

    restored = pd.read_csv(
        path,
        parse_dates=["prediction_date"],
    )

    pd.testing.assert_frame_equal(
        dataframe,
        restored,
    )


def test_save_comparison_dataframe(
    tmp_path: Path,
) -> None:
    """Preserve algorithm-specific missing metric values."""

    dataframe = pd.DataFrame({
        "algorithm": ["kmeans", "gmm"],
        "n_clusters": [4, 9],
        "silhouette_score": [0.3686, 0.0342],
        "inertia": [1000.0, np.nan],
        "bic": [np.nan, -11568.64],
        "selected": [True, False],
    })

    path = tmp_path / "comparison.csv"

    save_dataframe(dataframe, path)

    restored = pd.read_csv(path)

    pd.testing.assert_frame_equal(
        dataframe,
        restored,
    )


def test_empty_dataframe(
    tmp_path: Path,
) -> None:
    """Reject empty CSV artifacts."""

    path = tmp_path / "empty.csv"

    with pytest.raises(
        ValueError,
        match="empty dataframe",
    ):
        save_dataframe(
            pd.DataFrame(),
            path,
        )

    assert not path.exists()


def test_input_not_modified(
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    customer_inputs: pd.DataFrame,
    segment_names: dict[int, str],
) -> None:
    """Preserve inputs during model persistence."""

    original = customer_inputs.copy(
        deep=True
    )

    original_names = segment_names.copy()

    save_selected_model(
        fitted_pipeline,
        segment_names,
        {"algorithm": "kmeans"},
        tmp_path / "selected.joblib",
        customer_inputs,
    )

    pd.testing.assert_frame_equal(
        customer_inputs,
        original,
    )

    assert segment_names == original_names