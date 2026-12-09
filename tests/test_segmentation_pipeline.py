"""Integration tests for the customer segmentation pipeline."""

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.segmentation import pipeline as segmentation_pipeline
from src.segmentation.dataset import (
    get_segmentation_inputs,
    load_segmentation_dataset,
)
from src.utils.config import load_config


@pytest.fixture(scope="module")
def historical_dataset() -> pd.DataFrame:
    """Load the verified historical customer dataset."""

    return load_segmentation_dataset()


@pytest.fixture
def isolated_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """Redirect pipeline artifacts to temporary directories."""

    config = deepcopy(load_config())

    config["paths"]["model_artifacts"] = str(
        tmp_path / "models"
    )

    config["paths"]["processed_data"] = str(
        tmp_path / "processed"
    )

    monkeypatch.setattr(
        segmentation_pipeline,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        segmentation_pipeline,
        "get_project_path",
        lambda path: Path(path),
    )

    return config


@pytest.fixture
def segmentation_result(
    isolated_config: dict,
    historical_dataset: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """Execute the complete pipeline in an isolated directory."""

    monkeypatch.setattr(
        segmentation_pipeline,
        "load_segmentation_dataset",
        lambda: historical_dataset.copy(deep=True),
    )

    return segmentation_pipeline.run_segmentation()


def test_complete_segmentation_workflow(
    segmentation_result: dict,
) -> None:
    """Verify the complete segmentation workflow."""

    assert set(segmentation_result) == {
        "metadata",
        "comparison",
        "assignments",
        "profiles",
        "segment_names",
        "paths",
    }

    metadata = segmentation_result["metadata"]

    assert metadata["algorithm"] == "kmeans"

    assert metadata["n_clusters"] == 4

    assert metadata["n_customers"] == 5224

    assert metadata["n_features"] == 8

    assert metadata["random_seed"] == 42

    assert segmentation_result["assignments"].shape == (
        5224,
        4,
    )

    assert segmentation_result["profiles"].shape == (
        4,
        50,
    )


def test_all_artifacts_created(
    segmentation_result: dict,
    tmp_path: Path,
) -> None:
    """Verify all six artifacts are saved in isolation."""

    paths = segmentation_result["paths"]

    assert len(paths) == 6

    for path in paths.values():

        assert path.exists()

        assert path.stat().st_size > 0

        assert path.is_relative_to(tmp_path)


def test_saved_predictions(
    segmentation_result: dict,
    historical_dataset: pd.DataFrame,
) -> None:
    """Verify restored predictions match customer assignments."""

    path = segmentation_result["paths"][
        "selected_model"
    ]

    artifact = joblib.load(path)

    X = get_segmentation_inputs(
        historical_dataset
    )

    predictions = artifact["pipeline"].predict(X)

    assignments = segmentation_result["assignments"]

    np.testing.assert_array_equal(
        predictions,
        assignments["cluster_id"].to_numpy(),
    )

    assert artifact["segment_names"] == (
        segmentation_result["segment_names"]
    )

    assert artifact["feature_columns"] == (
        X.columns.tolist()
    )

    assert artifact["metadata"] == (
        segmentation_result["metadata"]
    )


def test_comparison_integrity(
    segmentation_result: dict,
) -> None:
    """Verify candidate comparison and model selection."""

    comparison = segmentation_result["comparison"]

    assert len(comparison) == 18

    assert comparison["selected"].sum() == 1

    assert not comparison.duplicated(
        subset=[
            "algorithm",
            "n_clusters",
        ]
    ).any()

    selected = comparison.loc[
        comparison["selected"]
    ].iloc[0]

    metadata = segmentation_result["metadata"]

    assert selected["algorithm"] == metadata["algorithm"]

    assert selected["n_clusters"] == metadata["n_clusters"]

    assert np.isclose(
        selected["silhouette_score"],
        metadata["silhouette_score"],
    )

    assert np.isclose(
        selected["davies_bouldin_index"],
        metadata["davies_bouldin_index"],
    )


def test_customer_population_integrity(
    segmentation_result: dict,
    historical_dataset: pd.DataFrame,
) -> None:
    """Verify every historical customer is assigned once."""

    assignments = segmentation_result["assignments"]

    profiles = segmentation_result["profiles"]

    assert assignments["customer_id"].is_unique

    assert not assignments.isna().any().any()

    assert set(assignments["customer_id"]) == set(
        historical_dataset["customer_id"]
    )

    assert profiles["customer_count"].sum() == len(
        historical_dataset
    )

    assert np.isclose(
        profiles["customer_share_pct"].sum(),
        100.0,
    )


def test_historical_revenue_integrity(
    segmentation_result: dict,
    historical_dataset: pd.DataFrame,
) -> None:
    """Verify customer segmentation preserves revenue."""

    profiles = segmentation_result["profiles"]

    assert np.isclose(
        profiles["historical_revenue"].sum(),
        historical_dataset["monetary_total"].sum(),
    )

    assert np.isclose(
        profiles["revenue_share_pct"].sum(),
        100.0,
    )


def test_saved_csv_consistency(
    segmentation_result: dict,
) -> None:
    """Verify saved CSV results match in-memory results."""

    paths = segmentation_result["paths"]

    assignments = pd.read_csv(
        paths["assignments"],
        parse_dates=["prediction_date"],
    )

    profiles = pd.read_csv(
        paths["profiles"],
    )

    comparison = pd.read_csv(
        paths["comparison"],
    )

    pd.testing.assert_frame_equal(
        assignments,
        segmentation_result["assignments"],
        check_dtype=False,
    )

    pd.testing.assert_frame_equal(
        profiles,
        segmentation_result["profiles"],
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10,
    )

    pd.testing.assert_frame_equal(
        comparison,
        segmentation_result["comparison"],
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10,
    )


def test_invalid_model_selection(
    isolated_config: dict,
    historical_dataset: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject comparison results without a selected model."""

    monkeypatch.setattr(
        segmentation_pipeline,
        "load_segmentation_dataset",
        lambda: historical_dataset.copy(deep=True),
    )

    comparison = pd.DataFrame({
        "algorithm": ["kmeans", "gmm"],
        "n_clusters": [4, 9],
        "selected": [False, False],
    })

    monkeypatch.setattr(
        segmentation_pipeline,
        "compare_segmentation_models",
        lambda X: (comparison, None, {}),
    )

    with pytest.raises(
        RuntimeError,
        match="Exactly one segmentation model",
    ):
        segmentation_pipeline.run_segmentation()


def test_pipeline_summary(
    segmentation_result: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """Verify command-line summary output."""

    monkeypatch.setattr(
        segmentation_pipeline,
        "run_segmentation",
        lambda: segmentation_result,
    )

    segmentation_pipeline.main()

    output = capsys.readouterr().out

    assert "CUSTOMER SEGMENTATION SUMMARY" in output

    assert "CUSTOMER SEGMENT PROFILES" in output

    assert "SAVED ARTIFACTS" in output

    assert "SEGMENTATION PIPELINE COMPLETED" in output