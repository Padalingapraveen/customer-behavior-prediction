
"""Tests for provisional classical model selection."""

import json

import pandas as pd
import pytest

from src.models.model_selection import (
    build_selection_metadata,
    select_classification_candidate,
    select_regression_candidate,
)

from src.utils.config import load_config


@pytest.fixture
def classification_records() -> pd.DataFrame:
    """Create representative classification experiments."""

    config = load_config()

    threshold = config["modeling"][
        "classification"
    ]["probability_threshold"]

    return pd.DataFrame([
        {
            "model_name": name,
            "experiment_id": f"experiment_{name}",
            "artifact_path": f"{name}.joblib",
            "random_seed": 42,
            "validation_customers": 100,
            "threshold": threshold,
            "accuracy": (tn + tp) / 100,
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "f1_score": (
                2 * tp / (2 * tp + fp + fn)
            ),
            "roc_auc": auc,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "cv_folds": 5,
            "cv_roc_auc_mean": 0.79,
            "cv_roc_auc_std": 0.02,
            "parameters": json.dumps({
                "random_state": 42,
            }),
        }
        for name, auc, tn, fp, fn, tp in [
            ("lightgbm", 0.85, 40, 10, 10, 40),
            ("random_forest", 0.82, 38, 12, 12, 38),
            ("xgboost", 0.90, 0, 50, 0, 50),
            ("decision_tree", 0.75, 35, 15, 15, 35),
        ]
    ])


@pytest.fixture
def regression_records() -> pd.DataFrame:
    """Create baseline and optimized regression records."""

    return pd.DataFrame([
        {
            "model_name": "clv_regression",
            "experiment_id": "baseline",
            "artifact_path": "baseline.joblib",
            "random_seed": 42,
            "validation_customers": 100,
            "mae": 500.0,
            "rmse": 1000.0,
            "r2": 0.42,
            "cv_folds": 5,
            "cv_r2_mean": 0.46,
            "cv_r2_std": 0.10,
            "parameters": json.dumps({
                "estimator": "RandomForestRegressor",
            }),
        },
        {
            "model_name": "clv_regression",
            "experiment_id": "optimized",
            "artifact_path": "optimized.joblib",
            "random_seed": 42,
            "validation_customers": 100,
            "mae": 400.0,
            "rmse": 800.0,
            "r2": 0.66,
            "cv_folds": 5,
            "cv_r2_mean": 0.51,
            "cv_r2_std": 0.04,
            "parameters": json.dumps({
                "estimator": "ExtraTreesRegressor",
            }),
        },
    ])


def test_select_classifier(
    classification_records: pd.DataFrame,
) -> None:
    """Select the highest eligible classifier."""

    result = select_classification_candidate(
        classification_records
    )

    assert result["model_name"] == "lightgbm"
    assert result["validation_targets_met"]
    assert result["selection_status"] == "provisional"


def test_exclude_single_class_classifier(
    classification_records: pd.DataFrame,
) -> None:
    """Exclude single-class predictions despite high AUC."""

    result = select_classification_candidate(
        classification_records
    )

    assert result["model_name"] != "xgboost"


def test_classifier_artifact_identity(
    classification_records: pd.DataFrame,
) -> None:
    """Preserve the exact selected experiment artifact."""

    result = select_classification_candidate(
        classification_records
    )

    assert result["artifact_path"] == "lightgbm.joblib"

    assert result["experiment_id"] == (
        "experiment_lightgbm"
    )


def test_empty_classification_records() -> None:
    """Reject empty classification experiments."""

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        select_classification_candidate(
            pd.DataFrame()
        )


def test_no_eligible_classifier(
    classification_records: pd.DataFrame,
) -> None:
    """Reject selection when no classifier meets targets."""

    classification_records["roc_auc"] = 0.50

    with pytest.raises(
        ValueError,
        match="No classifier",
    ):
        select_classification_candidate(
            classification_records
        )


def test_classifier_recall_requirement(
    classification_records: pd.DataFrame,
) -> None:
    """Reject classifiers below the recall requirement."""

    classification_records.loc[
        classification_records["model_name"]
        == "lightgbm",
        "recall",
    ] = 0.50

    result = select_classification_candidate(
        classification_records
    )

    assert result["model_name"] == "random_forest"


def test_select_regressor(
    regression_records: pd.DataFrame,
) -> None:
    """Select the highest eligible CLV experiment."""

    result = select_regression_candidate(
        regression_records
    )

    assert result["experiment_id"] == "optimized"
    assert result["metrics"]["r2"] == 0.66
    assert result["validation_targets_met"]


def test_regression_cv_limitation(
    regression_records: pd.DataFrame,
) -> None:
    """Preserve the cross-validation target limitation."""

    result = select_regression_candidate(
        regression_records
    )

    assert not result["cross_validation"]["target_met"]


def test_empty_regression_records() -> None:
    """Reject empty regression experiments."""

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        select_regression_candidate(
            pd.DataFrame()
        )


def test_no_eligible_regressor(
    regression_records: pd.DataFrame,
) -> None:
    """Reject selection below the regression target."""

    regression_records["r2"] = 0.30

    with pytest.raises(
        ValueError,
        match="No regressor",
    ):
        select_regression_candidate(
            regression_records
        )


def test_selection_metadata(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Build complete provisional selection metadata."""

    metadata = build_selection_metadata(
        classification_records,
        regression_records,
    )

    assert metadata["schema_version"] == "1.0"

    assert metadata["selection_status"] == (
        "provisional"
    )

    assert metadata["evaluation_partition"] == (
        "validation"
    )

    assert not metadata[
        "independent_test_evaluated"
    ]

    assert metadata["validation_customers"] == 100

    assert metadata["experiment_summary"] == {
        "classification_experiments": 4,
        "regression_experiments": 2,
        "eligible_classifiers": 2,
        "eligible_regressors": 1,
    }


def test_metadata_json_serialization(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Ensure strict JSON-compatible metadata."""

    metadata = build_selection_metadata(
        classification_records,
        regression_records,
    )

    serialized = json.dumps(
        metadata,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored == metadata


def test_mismatched_validation_counts(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Reject inconsistent validation customer counts."""

    regression_records["validation_customers"] = 200

    with pytest.raises(
        ValueError,
        match="validation counts differ",
    ):
        build_selection_metadata(
            classification_records,
            regression_records,
        )


def test_mismatched_random_seeds(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Reject inconsistent selected experiment seeds."""

    regression_records["random_seed"] = 99

    with pytest.raises(
        ValueError,
        match="random seeds differ",
    ):
        build_selection_metadata(
            classification_records,
            regression_records,
        )


def test_metadata_limitations(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Record known evaluation limitations."""

    metadata = build_selection_metadata(
        classification_records,
        regression_records,
    )

    limitations = " ".join(
        metadata["limitations"]
    )

    assert "independent test" in limitations
    assert "ANN" in limitations
    assert "cross-validation" in limitations
    assert "one class" in limitations


def test_selection_preserves_inputs(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Ensure model selection does not modify records."""

    original_classification = (
        classification_records.copy(deep=True)
    )

    original_regression = (
        regression_records.copy(deep=True)
    )

    build_selection_metadata(
        classification_records,
        regression_records,
    )

    pd.testing.assert_frame_equal(
        classification_records,
        original_classification,
    )

    pd.testing.assert_frame_equal(
        regression_records,
        original_regression,
    )
