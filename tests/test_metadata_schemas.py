"""Unit tests for selected model metadata contracts."""

from typing import Any

import pytest
from pydantic import ValidationError

from api.schemas.metadata import (
    ClassificationMetrics,
    ClassifierMetadata,
    ModelMetadataResponse,
    RegressionMetrics,
    RegressorMetadata,
)
from api.schemas.prediction import MODEL_FEATURE_COLUMNS


@pytest.fixture
def classifier_metrics() -> dict[str, float]:
    """Return valid classification metrics."""

    return {
        "accuracy": 0.752551,
        "precision": 0.754491,
        "recall": 0.841871,
        "f1_score": 0.795789,
        "roc_auc": 0.810311,
        "specificity": 0.632836,
    }


@pytest.fixture
def regressor_metrics() -> dict[str, float]:
    """Return valid regression metrics."""

    return {
        "mae": 465.327896,
        "rmse": 2993.830616,
        "r2": 0.660733,
    }


@pytest.fixture
def classifier_metadata(
    classifier_metrics: dict[str, float],
) -> dict[str, Any]:
    """Return valid provisional classifier metadata."""

    return {
        "model_name": "lightgbm",
        "experiment_id": "churn_experiment",
        "artifact_filename": "lightgbm_version.joblib",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "threshold": 0.5,
        "validation_customers": 784,
        "metrics": classifier_metrics,
        "cv_roc_auc_mean": 0.797779,
        "cv_roc_auc_std": 0.014672,
        "validation_targets_met": True,
        "cv_target_met": False,
    }


@pytest.fixture
def regressor_metadata(
    regressor_metrics: dict[str, float],
) -> dict[str, Any]:
    """Return valid provisional regressor metadata."""

    return {
        "model_name": "clv_regression",
        "algorithm": "ExtraTreesRegressor",
        "experiment_id": "clv_experiment",
        "artifact_filename": "clv_version.joblib",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "validation_customers": 784,
        "metrics": regressor_metrics,
        "cv_r2_mean": 0.506726,
        "cv_r2_std": 0.040568,
        "validation_targets_met": True,
        "cv_target_met": False,
    }


@pytest.fixture
def valid_metadata(
    classifier_metadata: dict[str, Any],
    regressor_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Return complete serving model metadata."""

    return {
        "churn_model": classifier_metadata,
        "clv_model": regressor_metadata,
        "feature_count": 21,
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "independent_test_evaluated": False,
        "limitations": [
            "Independent test evaluation is pending.",
            "Cross-validation targets are not satisfied.",
        ],
    }


def test_classification_metrics(
    classifier_metrics: dict[str, float],
) -> None:
    """Accept valid classification metrics."""

    metrics = ClassificationMetrics(
        **classifier_metrics
    )

    assert metrics.roc_auc == 0.810311


@pytest.mark.parametrize(
    "field",
    [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "specificity",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_classification_metrics(
    classifier_metrics: dict[str, float],
    field: str,
    value: float,
) -> None:
    """Reject invalid classification metrics."""

    classifier_metrics[field] = value

    with pytest.raises(ValidationError):
        ClassificationMetrics(**classifier_metrics)


def test_regression_metrics(
    regressor_metrics: dict[str, float],
) -> None:
    """Accept valid regression metrics."""

    metrics = RegressionMetrics(
        **regressor_metrics
    )

    assert metrics.r2 == 0.660733


@pytest.mark.parametrize(
    "value",
    [-2.5, -0.5, 0.0, 1.0],
)
def test_valid_r2_values(
    regressor_metrics: dict[str, float],
    value: float,
) -> None:
    """Accept legitimate negative R-squared values."""

    regressor_metrics["r2"] = value

    metrics = RegressionMetrics(
        **regressor_metrics
    )

    assert metrics.r2 == value


@pytest.mark.parametrize(
    "field,value",
    [
        ("mae", -1.0),
        ("rmse", -1.0),
        ("mae", float("nan")),
        ("rmse", float("inf")),
        ("r2", 1.01),
        ("r2", float("nan")),
        ("r2", float("-inf")),
    ],
)
def test_invalid_regression_metrics(
    regressor_metrics: dict[str, float],
    field: str,
    value: float,
) -> None:
    """Reject invalid regression metric values."""

    regressor_metrics[field] = value

    with pytest.raises(ValidationError):
        RegressionMetrics(**regressor_metrics)


def test_classifier_metadata(
    classifier_metadata: dict[str, Any],
) -> None:
    """Accept valid selected classifier metadata."""

    metadata = ClassifierMetadata(
        **classifier_metadata
    )

    assert metadata.selection_status == "provisional"
    assert metadata.validation_targets_met
    assert not metadata.cv_target_met


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", ""),
        ("experiment_id", ""),
        ("artifact_filename", ""),
        ("selection_status", "final"),
        ("evaluation_partition", "test"),
        ("threshold", 0.0),
        ("threshold", 1.0),
        ("validation_customers", 0),
        ("cv_roc_auc_mean", 1.1),
        ("cv_roc_auc_std", -1.0),
        ("validation_targets_met", "true"),
        ("cv_target_met", 0),
    ],
)
def test_invalid_classifier_metadata(
    classifier_metadata: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Reject invalid classifier metadata."""

    classifier_metadata[field] = value

    with pytest.raises(ValidationError):
        ClassifierMetadata(**classifier_metadata)


def test_regressor_metadata(
    regressor_metadata: dict[str, Any],
) -> None:
    """Accept valid selected regressor metadata."""

    metadata = RegressorMetadata(
        **regressor_metadata
    )

    assert metadata.algorithm == "ExtraTreesRegressor"
    assert not metadata.cv_target_met


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", ""),
        ("algorithm", ""),
        ("experiment_id", ""),
        ("artifact_filename", ""),
        ("selection_status", "final"),
        ("evaluation_partition", "test"),
        ("validation_customers", 0),
        ("cv_r2_mean", 1.01),
        ("cv_r2_mean", float("nan")),
        ("cv_r2_std", -1.0),
        ("validation_targets_met", "true"),
        ("cv_target_met", 0),
    ],
)
def test_invalid_regressor_metadata(
    regressor_metadata: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Reject invalid regressor metadata."""

    regressor_metadata[field] = value

    with pytest.raises(ValidationError):
        RegressorMetadata(**regressor_metadata)


def test_valid_metadata(
    valid_metadata: dict[str, Any],
) -> None:
    """Accept complete serving model metadata."""

    metadata = ModelMetadataResponse(
        **valid_metadata
    )

    assert metadata.feature_count == 21
    assert not metadata.independent_test_evaluated


def test_feature_count_mismatch(
    valid_metadata: dict[str, Any],
) -> None:
    """Reject incorrect model feature counts."""

    valid_metadata["feature_count"] = 20

    with pytest.raises(
        ValidationError,
        match="Feature count does not match",
    ):
        ModelMetadataResponse(**valid_metadata)


def test_feature_order_mismatch(
    valid_metadata: dict[str, Any],
) -> None:
    """Reject incorrectly ordered model features."""

    valid_metadata["feature_names"].reverse()

    with pytest.raises(
        ValidationError,
        match="Metadata features do not match",
    ):
        ModelMetadataResponse(**valid_metadata)


def test_unknown_feature(
    valid_metadata: dict[str, Any],
) -> None:
    """Reject unexpected model features."""

    valid_metadata["feature_names"][0] = "unknown"

    with pytest.raises(
        ValidationError,
        match="Metadata features do not match",
    ):
        ModelMetadataResponse(**valid_metadata)


def test_duplicate_feature(
    valid_metadata: dict[str, Any],
) -> None:
    """Reject duplicate model feature names."""

    valid_metadata["feature_names"][0] = (
        valid_metadata["feature_names"][1]
    )

    with pytest.raises(ValidationError):
        ModelMetadataResponse(**valid_metadata)


def test_independent_test_claim_rejected(
    valid_metadata: dict[str, Any],
) -> None:
    """Reject unsupported independent test claims."""

    valid_metadata["independent_test_evaluated"] = True

    with pytest.raises(ValidationError):
        ModelMetadataResponse(**valid_metadata)


@pytest.mark.parametrize(
    "value",
    [[], [""], ["   "], None],
)
def test_invalid_limitations(
    valid_metadata: dict[str, Any],
    value: Any,
) -> None:
    """Require meaningful model limitations."""

    valid_metadata["limitations"] = value

    with pytest.raises(ValidationError):
        ModelMetadataResponse(**valid_metadata)


@pytest.mark.parametrize(
    "field",
    [
        "churn_model",
        "clv_model",
        "feature_count",
        "feature_names",
        "independent_test_evaluated",
        "limitations",
    ],
)
def test_missing_metadata_fields(
    valid_metadata: dict[str, Any],
    field: str,
) -> None:
    """Reject incomplete serving model metadata."""

    valid_metadata.pop(field)

    with pytest.raises(ValidationError):
        ModelMetadataResponse(**valid_metadata)


def test_extra_metadata_field(
    valid_metadata: dict[str, Any],
) -> None:
    """Reject unsupported metadata fields."""

    valid_metadata["unexpected"] = True

    with pytest.raises(ValidationError):
        ModelMetadataResponse(**valid_metadata)


def test_metadata_json_roundtrip(
    valid_metadata: dict[str, Any],
) -> None:
    """Verify metadata JSON serialization."""

    metadata = ModelMetadataResponse(
        **valid_metadata
    )

    restored = ModelMetadataResponse.model_validate_json(
        metadata.model_dump_json()
    )

    assert restored == metadata


@pytest.mark.parametrize("value", [-2.5, 0.0, 1.0])
def test_valid_cv_r2(regressor_metadata: dict[str, Any], value: float) -> None:
    """Accept finite CV R-squared values at or below one."""
    regressor_metadata["cv_r2_mean"] = value
    assert RegressorMetadata(**regressor_metadata).cv_r2_mean == value
