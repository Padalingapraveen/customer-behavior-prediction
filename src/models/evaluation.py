
"""Validate and compare classical machine learning experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.experiment_logger import EXPERIMENT_COLUMNS
from src.models.regression_logger import REGRESSION_COLUMNS
from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLASSIFICATION_MODELS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "knn",
)


def validate_common_records(
    records: pd.DataFrame,
    required_columns: list[str],
    artifact_directory: Path,
) -> None:
    """Validate shared experiment metadata and artifact references."""

    if records.empty:
        raise ValueError("Experiment records cannot be empty")

    if records.columns.duplicated().any():
        raise ValueError("Duplicate experiment columns")

    missing = set(required_columns).difference(records.columns)

    if missing:
        raise ValueError(
            f"Missing experiment columns: {sorted(missing)}"
        )

    if records[required_columns].isna().any().any():
        raise ValueError("Missing experiment values")

    if records["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment identifiers")

    if records["artifact_path"].duplicated().any():
        raise ValueError("Duplicate artifact references")

    for column in [
        "experiment_id",
        "model_name",
        "artifact_path",
    ]:
        if not records[column].map(
            lambda value: isinstance(value, str)
            and bool(value.strip())
        ).all():
            raise ValueError(f"Invalid values in {column}")

    dates = pd.to_datetime(
        records["timestamp"],
        errors="raise",
        utc=True,
        format="mixed",
    )

    if dates.isna().any():
        raise ValueError("Invalid experiment timestamps")

    config = load_config()

    for column in [
        "random_seed",
        "training_customers",
        "validation_customers",
        "cv_folds",
    ]:
        values = pd.to_numeric(
            records[column],
            errors="raise",
        ).to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values != np.floor(values)).any()
        ):
            raise ValueError(
                f"Invalid integer values in {column}"
            )

    if not records["random_seed"].eq(
        config["project"]["random_seed"]
    ).all():
        raise ValueError("Unexpected experiment random seed")

    for column in [
        "training_customers",
        "validation_customers",
    ]:
        if (records[column] <= 0).any():
            raise ValueError(
                f"Invalid customer counts in {column}"
            )

        if records[column].nunique() != 1:
            raise ValueError(
                f"Inconsistent customer counts in {column}"
            )

    if (records["cv_folds"] < 2).any():
        raise ValueError("Invalid cross-validation fold count")

    for column in [
        "cv_seconds",
        "training_seconds",
    ]:
        values = records[column].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError(
                f"Invalid timing values in {column}"
            )

    for parameters in records["parameters"]:
        try:
            parsed = json.loads(parameters)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Invalid experiment parameters"
            ) from error

        if not isinstance(parsed, dict):
            raise ValueError(
                "Experiment parameters must be a dictionary"
            )

    root = artifact_directory.resolve()

    for filename in records["artifact_path"]:
        path = (root / filename).resolve()

        if (
            Path(filename).name != filename
            or path.parent != root
            or path.suffix != ".joblib"
        ):
            raise ValueError(
                f"Invalid artifact reference: {filename}"
            )

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing model artifact: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty model artifact: {path}"
            )


def validate_classification_records(
    records: pd.DataFrame,
    artifact_directory: Path,
) -> None:
    """Validate classification metrics and confusion matrices."""

    validate_common_records(
        records,
        EXPERIMENT_COLUMNS,
        artifact_directory,
    )

    if records["model_name"].duplicated().any():
        raise ValueError(
            "Duplicate classification model records"
        )

    if set(records["model_name"]) != set(
        CLASSIFICATION_MODELS
    ):
        raise ValueError(
            "Unexpected classification model collection"
        )

    config = load_config()["modeling"]

    if not records["cv_folds"].eq(
        config["cross_validation"]["n_splits"]
    ).all():
        raise ValueError(
            "Unexpected classification CV fold count"
        )

    metric_columns = [
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    values = records[metric_columns].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError(
            "Classification metrics must be between zero and one"
        )

    threshold = float(
        config["classification"]["probability_threshold"]
    )

    if not 0 < threshold < 1:
        raise ValueError(
            "Invalid configured classification threshold"
        )

    if not np.allclose(
        records["threshold"],
        threshold,
    ):
        raise ValueError(
            "Inconsistent classification thresholds"
        )

    confusion_columns = [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]

    confusion = records[
        confusion_columns
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(confusion).all()
        or (confusion < 0).any()
        or (confusion != np.floor(confusion)).any()
    ):
        raise ValueError(
            "Invalid confusion matrix counts"
        )

    if not np.array_equal(
        confusion.sum(axis=1),
        records["validation_customers"].to_numpy(),
    ):
        raise ValueError(
            "Confusion matrix customer count mismatch"
        )

    actual_negatives = (
        records["true_negatives"]
        + records["false_positives"]
    )

    actual_positives = (
        records["true_positives"]
        + records["false_negatives"]
    )

    if (
        (actual_negatives <= 0).any()
        or (actual_positives <= 0).any()
        or actual_negatives.nunique() != 1
        or actual_positives.nunique() != 1
    ):
        raise ValueError(
            "Inconsistent validation class distribution"
        )

    for row in records.itertuples(index=False):
        tn = row.true_negatives
        fp = row.false_positives
        fn = row.false_negatives
        tp = row.true_positives

        accuracy = (tn + tp) / (tn + fp + fn + tp)

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = tp / (tp + fn)

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        expected = [
            accuracy,
            precision,
            recall,
            f1,
        ]

        recorded = [
            row.accuracy,
            row.precision,
            row.recall,
            row.f1_score,
        ]

        if not np.allclose(
            expected,
            recorded,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError(
                "Classification metric inconsistency: "
                f"{row.model_name}"
            )

    logger.info(
        "Validated %d classification experiments",
        len(records),
    )


def validate_regression_records(
    records: pd.DataFrame,
    artifact_directory: Path,
) -> None:
    """Validate regression experiment records."""

    validate_common_records(
        records,
        REGRESSION_COLUMNS,
        artifact_directory,
    )

    if not records["model_name"].eq(
        "clv_regression"
    ).all():
        raise ValueError(
            "Unexpected regression model name"
        )

    config = load_config()["modeling"]

    if not records["cv_folds"].eq(
        config["regression_cross_validation"]["n_splits"]
    ).all():
        raise ValueError(
            "Unexpected regression CV fold count"
        )

    metric_columns = [
        "cv_r2_mean",
        "cv_r2_std",
        "mae",
        "rmse",
        "r2",
    ]

    values = records[metric_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite regression metrics"
        )

    if (
        records[["mae", "rmse", "cv_r2_std"]] < 0
    ).any().any():
        raise ValueError(
            "Negative regression error or deviation"
        )

    if (
        records[["r2", "cv_r2_mean"]] > 1
    ).any().any():
        raise ValueError(
            "R-squared cannot exceed one"
        )

    if (
        records["rmse"] + 1e-8 < records["mae"]
    ).any():
        raise ValueError(
            "RMSE cannot be smaller than MAE"
        )

    logger.info(
        "Validated %d regression experiments",
        len(records),
    )


def rank_classification_models(
    records: pd.DataFrame,
) -> pd.DataFrame:
    """Rank validated classifiers and check PRD targets."""

    targets = load_config()[
        "modeling"
    ]["performance_targets"]

    result = records.copy(deep=True)

    result["auc_target_met"] = (
        result["roc_auc"]
        >= targets["churn_roc_auc"]
    )

    result["recall_target_met"] = (
        result["recall"]
        >= targets["churn_recall"]
    )

    result["all_targets_met"] = (
        result["auc_target_met"]
        & result["recall_target_met"]
    )

    result["specificity"] = (
        result["true_negatives"]
        / (
            result["true_negatives"]
            + result["false_positives"]
        )
    )

    result["predicted_churn_rate"] = (
        (
            result["true_positives"]
            + result["false_positives"]
        )
        / result["validation_customers"]
    )

    result["single_class_prediction"] = (
        result["predicted_churn_rate"].isin(
            [0.0, 1.0]
        )
    )

    result = result.sort_values(
        [
            "roc_auc",
            "recall",
            "f1_score",
            "model_name",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    result.insert(
        0,
        "rank",
        np.arange(1, len(result) + 1),
    )

    return result


def rank_regression_models(
    records: pd.DataFrame,
) -> pd.DataFrame:
    """Rank validated regression experiments."""

    target = load_config()[
        "modeling"
    ]["performance_targets"]["clv_r2"]

    result = records.copy(deep=True)

    result["r2_target_met"] = (
        result["r2"] >= target
    )

    result = result.sort_values(
        [
            "r2",
            "rmse",
            "mae",
            "experiment_id",
        ],
        ascending=[
            False,
            True,
            True,
            True,
        ],
    ).reset_index(drop=True)

    result.insert(
        0,
        "rank",
        np.arange(1, len(result) + 1),
    )

    return result


def load_experiment_records() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load and validate existing experiment logs."""

    config = load_config()

    directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    output = config["modeling"]["output"]

    classification = pd.read_csv(
        directory / output["experiment_log"]
    )

    regression = pd.read_csv(
        directory / output["regression_experiment_log"]
    )

    validate_classification_records(
        classification,
        directory,
    )

    validate_regression_records(
        regression,
        directory,
    )

    for column in [
        "training_customers",
        "validation_customers",
    ]:
        if (
            classification[column].iloc[0]
            != regression[column].iloc[0]
        ):
            raise ValueError(
                f"Classification and regression {column} mismatch"
            )

    return classification, regression
