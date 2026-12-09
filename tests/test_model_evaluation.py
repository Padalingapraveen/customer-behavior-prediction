
"""Tests for classical model experiment evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.evaluation import (
    CLASSIFICATION_MODELS,
    rank_classification_models,
    rank_regression_models,
    validate_classification_records,
    validate_regression_records,
)
from src.utils.config import load_config


@pytest.fixture
def classification_records(
    tmp_path: Path,
) -> pd.DataFrame:
    """Create representative classification experiments."""

    config = load_config()

    records = []

    for index, model in enumerate(
        CLASSIFICATION_MODELS
    ):
        filename = f"{model}_{index}.joblib"

        # Placeholder for file existence validation only.
        (tmp_path / filename).write_bytes(
            b"test artifact"
        )

        tn, fp, fn, tp = 40, 10, 10, 40

        records.append({
            "experiment_id": f"classification_{index}",
            "timestamp": "2026-12-09T10:00:00",
            "model_name": model,
            "random_seed": config["project"]["random_seed"],
            "training_customers": 400,
            "validation_customers": 100,
            "cv_folds": config["modeling"][
                "cross_validation"
            ]["n_splits"],
            "cv_roc_auc_mean": 0.79,
            "cv_roc_auc_std": 0.02,
            "accuracy": 0.8,
            "precision": 0.8,
            "recall": 0.8,
            "f1_score": 0.8,
            "roc_auc": 0.78 + index * 0.01,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "threshold": config["modeling"][
                "classification"
            ]["probability_threshold"],
            "cv_seconds": 2.0,
            "training_seconds": 1.0,
            "parameters": "{}",
            "artifact_path": filename,
        })

    return pd.DataFrame(records)


@pytest.fixture
def regression_records(
    tmp_path: Path,
) -> pd.DataFrame:
    """Create baseline and optimized regression records."""

    config = load_config()

    records = []

    for index, r2 in enumerate([0.42, 0.66]):
        filename = f"clv_regression_{index}.joblib"

        (tmp_path / filename).write_bytes(
            b"test artifact"
        )

        records.append({
            "experiment_id": f"regression_{index}",
            "timestamp": "2026-12-09T10:00:00",
            "model_name": "clv_regression",
            "random_seed": config["project"]["random_seed"],
            "training_customers": 400,
            "validation_customers": 100,
            "cv_folds": config["modeling"][
                "regression_cross_validation"
            ]["n_splits"],
            "cv_r2_mean": 0.4 + index * 0.1,
            "cv_r2_std": 0.05,
            "mae": 500.0 - index * 50,
            "rmse": 1000.0 - index * 100,
            "r2": r2,
            "cv_seconds": 2.0,
            "training_seconds": 1.0,
            "parameters": "{}",
            "artifact_path": filename,
        })

    return pd.DataFrame(records)


def test_valid_classification(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Accept complete classification records."""

    validate_classification_records(
        classification_records,
        tmp_path,
    )


def test_valid_regression(
    regression_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Accept distinct regression experiments."""

    validate_regression_records(
        regression_records,
        tmp_path,
    )


def test_empty_records(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject empty experiment logs."""

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_classification_records(
            classification_records.iloc[:0],
            tmp_path,
        )


def test_missing_columns(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject incomplete experiment schemas."""

    with pytest.raises(ValueError, match="Missing experiment columns"):
        validate_classification_records(
            classification_records.drop(columns=["roc_auc"]),
            tmp_path,
        )


def test_missing_values(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject missing experiment values."""

    classification_records.loc[0, "roc_auc"] = np.nan

    with pytest.raises(ValueError, match="Missing experiment values"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_duplicate_experiment_ids(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject duplicate experiment identifiers."""

    classification_records["experiment_id"] = "duplicate"

    with pytest.raises(ValueError, match="Duplicate experiment"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_duplicate_artifacts(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject repeated artifact references."""

    classification_records["artifact_path"] = "duplicate.joblib"

    with pytest.raises(ValueError, match="Duplicate artifact"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_missing_artifact(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject references to missing models."""

    classification_records.loc[
        0, "artifact_path"
    ] = "missing.joblib"

    with pytest.raises(FileNotFoundError, match="Missing model artifact"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_empty_artifact(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject empty model artifacts."""

    filename = classification_records.loc[
        0, "artifact_path"
    ]

    (tmp_path / filename).write_bytes(b"")

    with pytest.raises(ValueError, match="Empty model artifact"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_invalid_artifact_path(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject references outside the artifact directory."""

    classification_records.loc[
        0, "artifact_path"
    ] = "../outside.joblib"

    with pytest.raises(ValueError, match="Invalid artifact reference"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_invalid_parameters(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject malformed parameter metadata."""

    classification_records.loc[
        0, "parameters"
    ] = "invalid-json"

    with pytest.raises(ValueError, match="Invalid experiment parameters"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_invalid_seed(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject experiments with an unexpected seed."""

    classification_records.loc[
        0, "random_seed"
    ] += 1

    with pytest.raises(ValueError, match="Unexpected experiment random seed"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_inconsistent_customer_counts(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject inconsistent dataset sizes."""

    classification_records.loc[
        0, "training_customers"
    ] += 1

    with pytest.raises(ValueError, match="Inconsistent customer counts"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_duplicate_model(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject duplicate classification model names."""

    classification_records.loc[
        0, "model_name"
    ] = classification_records.loc[1, "model_name"]

    with pytest.raises(ValueError, match="Duplicate classification"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_missing_model(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Require all six classical classifiers."""

    with pytest.raises(ValueError, match="Unexpected classification"):
        validate_classification_records(
            classification_records.iloc[:5],
            tmp_path,
        )


@pytest.mark.parametrize(
    "metric,value",
    [
        ("roc_auc", 1.1),
        ("recall", -0.1),
        ("precision", np.inf),
        ("cv_roc_auc_std", -0.01),
    ],
)
def test_invalid_classification_metrics(
    classification_records: pd.DataFrame,
    tmp_path: Path,
    metric: str,
    value: float,
) -> None:
    """Reject invalid classification metric ranges."""

    classification_records.loc[0, metric] = value

    with pytest.raises(ValueError, match="Classification metrics"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_invalid_threshold(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Require the common evaluation threshold."""

    classification_records.loc[0, "threshold"] = 0.9

    with pytest.raises(ValueError, match="Inconsistent classification thresholds"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_negative_confusion_count(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject negative confusion matrix counts."""

    classification_records.loc[0, "true_negatives"] = -1

    with pytest.raises(ValueError, match="Invalid confusion matrix"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_confusion_count_mismatch(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify confusion matrix population."""

    classification_records.loc[0, "true_positives"] += 1

    with pytest.raises(ValueError, match="customer count mismatch"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_inconsistent_class_distribution(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Require identical validation class distributions."""

    classification_records.loc[0, "true_negatives"] -= 1

    classification_records.loc[0, "true_positives"] += 1

    with pytest.raises(ValueError, match="Inconsistent validation class"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_metric_consistency(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject metrics inconsistent with confusion counts."""

    classification_records.loc[0, "accuracy"] = 0.9

    with pytest.raises(ValueError, match="Classification metric inconsistency"):
        validate_classification_records(
            classification_records,
            tmp_path,
        )


def test_classification_ranking(
    classification_records: pd.DataFrame,
) -> None:
    """Rank classifiers by validation ROC-AUC."""

    result = rank_classification_models(
        classification_records
    )

    assert result["roc_auc"].is_monotonic_decreasing

    assert result["rank"].tolist() == list(
        range(1, 7)
    )

    assert result.iloc[0]["model_name"] == "knn"


def test_classification_targets(
    classification_records: pd.DataFrame,
) -> None:
    """Verify configured performance target checks."""

    result = rank_classification_models(
        classification_records
    )

    targets = load_config()[
        "modeling"
    ]["performance_targets"]

    expected = (
        (result["roc_auc"] >= targets["churn_roc_auc"])
        & (result["recall"] >= targets["churn_recall"])
    )

    pd.testing.assert_series_equal(
        result["all_targets_met"],
        expected,
        check_names=False,
    )


def test_single_class_prediction(
    classification_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Identify a classifier predicting only churn."""

    values = {
        "true_negatives": 0,
        "false_positives": 50,
        "false_negatives": 0,
        "true_positives": 50,
        "accuracy": 0.5,
        "precision": 0.5,
        "recall": 1.0,
        "f1_score": 2 / 3,
    }

    for column, value in values.items():
        classification_records.loc[0, column] = value

    validate_classification_records(
        classification_records,
        tmp_path,
    )

    result = rank_classification_models(
        classification_records
    )

    row = result.loc[
        result["model_name"].eq(
            CLASSIFICATION_MODELS[0]
        )
    ].iloc[0]

    assert bool(row["single_class_prediction"])

    assert row["specificity"] == 0

    assert row["predicted_churn_rate"] == 1


def test_invalid_regression_name(
    regression_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Reject unsupported regression experiment names."""

    regression_records.loc[0, "model_name"] = "unknown"

    with pytest.raises(ValueError, match="Unexpected regression model"):
        validate_regression_records(
            regression_records,
            tmp_path,
        )


@pytest.mark.parametrize(
    "metric,value,message",
    [
        ("mae", -1.0, "Negative regression"),
        ("rmse", np.inf, "Non-finite regression"),
        ("r2", 1.1, "R-squared cannot exceed"),
        ("cv_r2_std", -0.1, "Negative regression"),
        ("rmse", 1.0, "RMSE cannot be smaller"),
    ],
)
def test_invalid_regression_metrics(
    regression_records: pd.DataFrame,
    tmp_path: Path,
    metric: str,
    value: float,
    message: str,
) -> None:
    """Reject mathematically invalid regression metrics."""

    regression_records.loc[0, metric] = value

    with pytest.raises(ValueError, match=message):
        validate_regression_records(
            regression_records,
            tmp_path,
        )


def test_negative_r2_allowed(
    regression_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Allow valid negative R-squared scores."""

    regression_records.loc[0, "r2"] = -0.5

    validate_regression_records(
        regression_records,
        tmp_path,
    )


def test_regression_ranking(
    regression_records: pd.DataFrame,
) -> None:
    """Rank regression experiments by R-squared."""

    result = rank_regression_models(
        regression_records
    )

    assert result["r2"].is_monotonic_decreasing

    assert result.iloc[0]["experiment_id"] == "regression_1"

    assert result["rank"].tolist() == [1, 2]


def test_regression_targets(
    regression_records: pd.DataFrame,
) -> None:
    """Verify CLV performance target flags."""

    result = rank_regression_models(
        regression_records
    )

    assert result["r2_target_met"].tolist() == [
        True,
        False,
    ]


def test_inputs_not_modified(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Ensure validation and ranking preserve experiment logs."""

    original_classification = classification_records.copy(
        deep=True
    )

    original_regression = regression_records.copy(
        deep=True
    )

    validate_classification_records(
        classification_records,
        tmp_path,
    )

    validate_regression_records(
        regression_records,
        tmp_path,
    )

    rank_classification_models(
        classification_records
    )

    rank_regression_models(
        regression_records
    )

    pd.testing.assert_frame_equal(
        classification_records,
        original_classification,
    )

    pd.testing.assert_frame_equal(
        regression_records,
        original_regression,
    )
