
"""Tests for reproducible SHAP metadata."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from src.explainability.shap_dataset import ShapPreparedData
from src.explainability.shap_engine import ShapExplanationResult
from src.explainability.shap_global import calculate_global_importance
from src.explainability.shap_customers import (
    select_representative_customers,
)
from src.explainability.shap_persistence import get_shap_paths
from src.explainability.shap_metadata import build_shap_metadata


@pytest.fixture
def metadata_inputs(tmp_path, monkeypatch):
    """Construct aligned synthetic explanation inputs."""

    feature_names = (
        "numeric__recency_days",
        "numeric__frequency",
    )

    customer_ids = (1001, 1002, 1003)

    values = np.array([
        [-1.0, -0.5],
        [1.0, 0.5],
        [0.1, -0.1],
    ])

    base_values = np.zeros(3)

    raw_scores = base_values + values.sum(axis=1)

    probabilities = expit(raw_scores)

    feature_values = np.array([
        [5.0, 10.0],
        [90.0, 1.0],
        [30.0, 5.0],
    ])

    features = pd.DataFrame(
        feature_values,
        columns=feature_names,
    )

    model_path = tmp_path / "lightgbm_test.joblib"
    model_path.write_bytes(b"synthetic artifact")

    monkeypatch.setattr(
        "src.explainability.shap_metadata.get_project_path",
        lambda _: tmp_path,
    )

    data = ShapPreparedData(
        pipeline=Pipeline([]),
        classifier=LGBMClassifier(),
        selection={
            "model_name": "lightgbm",
            "experiment_id": "test-experiment",
            "selection_status": "provisional",
            "artifact_path": model_path.name,
            "validation_customers": 3,
            "threshold": 0.5,
        },
        customer_ids=customer_ids,
        original_features=features.copy(),
        transformed_features=features.copy(),
        feature_names=feature_names,
        model_feature_names=feature_names,
        probabilities=probabilities.copy(),
        raw_scores=raw_scores.copy(),
        predictions=(
            probabilities >= 0.5
        ).astype(np.int64),
        threshold=0.5,
    )

    result = ShapExplanationResult(
        customer_ids=customer_ids,
        feature_names=feature_names,
        values=values,
        base_values=base_values,
        feature_values=feature_values,
        raw_scores=raw_scores,
        probabilities=probabilities,
        reconstructed_raw_scores=raw_scores.copy(),
        reconstructed_probabilities=probabilities.copy(),
        max_additivity_error=0.0,
        max_probability_error=0.0,
    )

    importance = calculate_global_importance(result)

    customers = select_representative_customers(
        result,
        data.threshold,
    )

    paths = get_shap_paths(tmp_path / "output")

    return data, result, importance, customers, paths


def test_metadata_structure(metadata_inputs):
    metadata = build_shap_metadata(*metadata_inputs)

    assert metadata["schema_version"] == "1.0.0"
    assert metadata["model"]["model_name"] == "lightgbm"

    assert len(
        metadata["model"]["artifact_sha256"]
    ) == 64

    assert metadata["dataset"]["customer_count"] == 3
    assert metadata["dataset"]["feature_count"] == 2
    assert metadata["dataset"]["local_record_count"] == 6

    assert len(metadata["artifacts"]) == 9
    assert len(metadata["representative_customers"]) == 3


def test_metadata_verification(metadata_inputs):
    metadata = build_shap_metadata(*metadata_inputs)

    verification = metadata["verification"]

    assert verification["max_additivity_error"] == 0
    assert verification["max_probability_error"] == 0
    assert verification["model_retrained"] is False

    assert (
        verification["independent_test_evaluated"]
        is False
    )


def test_global_summary(metadata_inputs):
    metadata = build_shap_metadata(*metadata_inputs)

    summary = metadata["global_summary"]

    assert summary["nonzero_feature_count"] == 2
    assert summary["positive_contributions"] == 3
    assert summary["negative_contributions"] == 3
    assert summary["zero_contributions"] == 0


def test_json_compatibility(metadata_inputs):
    metadata = build_shap_metadata(*metadata_inputs)

    restored = json.loads(
        json.dumps(metadata, allow_nan=False)
    )

    assert restored == metadata


def test_metadata_determinism(metadata_inputs):
    first = build_shap_metadata(*metadata_inputs)
    second = build_shap_metadata(*metadata_inputs)

    assert first == second


def test_customer_alignment(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = replace(
        result,
        customer_ids=(1003, 1002, 1001),
    )

    with pytest.raises(ValueError):
        build_shap_metadata(
            data, invalid, importance, customers, paths
        )


def test_feature_alignment(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = replace(
        result,
        feature_names=tuple(
            reversed(result.feature_names)
        ),
    )

    with pytest.raises(ValueError):
        build_shap_metadata(
            data, invalid, importance, customers, paths
        )


def test_probability_alignment(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = replace(
        result,
        probabilities=np.array([0.2, 0.8, 0.6]),
    )

    with pytest.raises(ValueError):
        build_shap_metadata(
            data, invalid, importance, customers, paths
        )


def test_raw_score_alignment(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = replace(
        result,
        raw_scores=result.raw_scores + 1,
    )

    with pytest.raises(ValueError):
        build_shap_metadata(
            data, invalid, importance, customers, paths
        )


def test_feature_value_alignment(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = replace(
        result,
        feature_values=result.feature_values + 1,
    )

    with pytest.raises(ValueError):
        build_shap_metadata(
            data, invalid, importance, customers, paths
        )


def test_invalid_importance(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = importance.copy()
    invalid.loc[0, "mean_absolute_shap"] = 999.0

    with pytest.raises(AssertionError):
        build_shap_metadata(
            data, result, invalid, customers, paths
        )


def test_invalid_representatives(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    invalid = customers.copy()
    invalid.loc[0, "customer_id"] = 9999

    with pytest.raises(AssertionError):
        build_shap_metadata(
            data, result, importance, invalid, paths
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("model_name", "random_forest"),
        ("selection_status", "final"),
        ("validation_customers", 999),
        ("threshold", 0.7),
        ("artifact_path", "../model.joblib"),
        ("artifact_path", "model.txt"),
    ],
)
def test_invalid_selection(metadata_inputs, key, value):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    selection = data.selection.copy()
    selection[key] = value

    invalid = replace(data, selection=selection)

    with pytest.raises(ValueError):
        build_shap_metadata(
            invalid, result, importance, customers, paths
        )


def test_missing_model_artifact(metadata_inputs):
    data, result, importance, customers, paths = (
        metadata_inputs
    )

    selection = data.selection.copy()
    selection["artifact_path"] = "missing.joblib"

    invalid = replace(data, selection=selection)

    with pytest.raises(FileNotFoundError):
        build_shap_metadata(
            invalid, result, importance, customers, paths
        )
