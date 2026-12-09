
"""Select provisional classical machine learning models."""

import json
from typing import Any

import numpy as np
import pandas as pd

from src.models.evaluation import (
    load_experiment_records,
    rank_classification_models,
    rank_regression_models,
)

from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


def select_classification_candidate(
    records: pd.DataFrame,
) -> dict[str, Any]:
    """Select the strongest eligible classical classifier."""

    if records.empty:
        raise ValueError(
            "Classification records cannot be empty"
        )

    ranked = rank_classification_models(records)

    eligible = ranked[
        ranked["all_targets_met"]
        & ~ranked["single_class_prediction"]
    ]

    if eligible.empty:
        raise ValueError(
            "No classifier satisfies the selection criteria"
        )

    selected = eligible.iloc[0]

    result = {
        "model_name": str(selected["model_name"]),
        "experiment_id": str(selected["experiment_id"]),
        "artifact_path": str(selected["artifact_path"]),
        "rank": int(selected["rank"]),
        "validation_customers": int(
            selected["validation_customers"]
        ),
        "random_seed": int(selected["random_seed"]),
        "threshold": float(selected["threshold"]),
        "metrics": {
            "accuracy": float(selected["accuracy"]),
            "precision": float(selected["precision"]),
            "recall": float(selected["recall"]),
            "f1_score": float(selected["f1_score"]),
            "roc_auc": float(selected["roc_auc"]),
            "specificity": float(selected["specificity"]),
        },
        "cross_validation": {
            "folds": int(selected["cv_folds"]),
            "roc_auc_mean": float(
                selected["cv_roc_auc_mean"]
            ),
            "roc_auc_std": float(
                selected["cv_roc_auc_std"]
            ),
        },
        "confusion_matrix": {
            "true_negatives": int(
                selected["true_negatives"]
            ),
            "false_positives": int(
                selected["false_positives"]
            ),
            "false_negatives": int(
                selected["false_negatives"]
            ),
            "true_positives": int(
                selected["true_positives"]
            ),
        },
        "parameters": json.loads(
            selected["parameters"]
        ),
        "validation_targets_met": True,
        "selection_status": "provisional",
        "selection_reason": (
            "Highest validation ROC-AUC among eligible "
            "classical classifiers, with recall and "
            "ROC-AUC targets satisfied and both classes "
            "represented in predictions."
        ),
    }

    logger.info(
        "Provisional classifier selected: %s",
        result["model_name"],
    )

    return result


def select_regression_candidate(
    records: pd.DataFrame,
) -> dict[str, Any]:
    """Select the strongest eligible CLV regression model."""

    if records.empty:
        raise ValueError(
            "Regression records cannot be empty"
        )

    ranked = rank_regression_models(records)

    eligible = ranked[ranked["r2_target_met"]]

    if eligible.empty:
        raise ValueError(
            "No regressor satisfies the selection criteria"
        )

    selected = eligible.iloc[0]

    parameters = json.loads(
        selected["parameters"]
    )

    target = float(
        load_config()["modeling"]
        ["performance_targets"]["clv_r2"]
    )

    result = {
        "model_name": str(selected["model_name"]),
        "experiment_id": str(selected["experiment_id"]),
        "artifact_path": str(selected["artifact_path"]),
        "rank": int(selected["rank"]),
        "validation_customers": int(
            selected["validation_customers"]
        ),
        "random_seed": int(selected["random_seed"]),
        "metrics": {
            "mae": float(selected["mae"]),
            "rmse": float(selected["rmse"]),
            "r2": float(selected["r2"]),
        },
        "cross_validation": {
            "folds": int(selected["cv_folds"]),
            "r2_mean": float(selected["cv_r2_mean"]),
            "r2_std": float(selected["cv_r2_std"]),
            "target_met": bool(
                selected["cv_r2_mean"] >= target
            ),
        },
        "parameters": parameters,
        "validation_targets_met": True,
        "selection_status": "provisional",
        "selection_reason": (
            "Highest validation R-squared among "
            "eligible CLV regression experiments."
        ),
    }

    logger.info(
        "Provisional regressor selected: %s",
        result["experiment_id"],
    )

    return result


def build_selection_metadata(
    classification: pd.DataFrame,
    regression: pd.DataFrame,
) -> dict[str, Any]:
    """Build JSON-compatible classical model metadata."""

    classifier = select_classification_candidate(
        classification
    )

    regressor = select_regression_candidate(
        regression
    )

    if (
        classifier["validation_customers"]
        != regressor["validation_customers"]
    ):
        raise ValueError(
            "Selected model validation counts differ"
        )

    if (
        classifier["random_seed"]
        != regressor["random_seed"]
    ):
        raise ValueError(
            "Selected model random seeds differ"
        )

    config = load_config()

    targets = config["modeling"][
        "performance_targets"
    ]

    ranked_classification = (
        rank_classification_models(classification)
    )

    ranked_regression = (
        rank_regression_models(regression)
    )

    eligible_classifiers = (
        ranked_classification["all_targets_met"]
        & ~ranked_classification[
            "single_class_prediction"
        ]
    )

    limitations = [
        (
            "Selection is based on validation data, "
            "not the independent test partition."
        ),
        (
            "Final churn model selection requires "
            "comparison with the ANN experiment."
        ),
        (
            "Customer-level random splitting at one "
            "prediction date does not establish "
            "temporal generalization."
        ),
    ]

    if not regressor["cross_validation"]["target_met"]:

        limitations.append(
            "Selected CLV regressor meets the validation "
            "R-squared target but not the mean "
            "cross-validation R-squared target."
        )

    if ranked_classification[
        "single_class_prediction"
    ].any():

        limitations.append(
            "At least one classifier predicts only "
            "one class at the configured threshold."
        )

    metadata = {
        "schema_version": "1.0",
        "evaluation_stage": "classical_ml",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "independent_test_evaluated": False,
        "random_seed": classifier["random_seed"],
        "validation_customers": (
            classifier["validation_customers"]
        ),
        "performance_targets": {
            "churn_roc_auc": float(
                targets["churn_roc_auc"]
            ),
            "churn_recall": float(
                targets["churn_recall"]
            ),
            "clv_r2": float(targets["clv_r2"]),
        },
        "experiment_summary": {
            "classification_experiments": int(
                len(classification)
            ),
            "regression_experiments": int(
                len(regression)
            ),
            "eligible_classifiers": int(
                eligible_classifiers.sum()
            ),
            "eligible_regressors": int(
                ranked_regression[
                    "r2_target_met"
                ].sum()
            ),
        },
        "selected_classifier": classifier,
        "selected_regressor": regressor,
        "limitations": limitations,
    }

    # Reject non-finite selected metrics.
    for candidate in (classifier, regressor):

        values = list(
            candidate["metrics"].values()
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Selected model contains non-finite metrics"
            )

    # Confirm strict JSON serialization.
    json.dumps(
        metadata,
        allow_nan=False,
    )

    logger.info(
        "Classical model selection metadata created"
    )

    return metadata


def run_model_selection() -> dict[str, Any]:
    """Load validated experiments and select candidates."""

    classification, regression = (
        load_experiment_records()
    )

    return build_selection_metadata(
        classification,
        regression,
    )
