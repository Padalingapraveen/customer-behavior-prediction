
"""Build reproducible SHAP explanation metadata."""

import logging
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.shap_dataset import ShapPreparedData
from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.explainability.shap_global import (
    calculate_global_importance,
    get_max_display,
)
from src.explainability.shap_customers import (
    select_representative_customers,
)
from src.explainability.shap_persistence import (
    validate_shap_paths,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
)
from src.utils.config import load_config, get_project_path


logger = logging.getLogger(__name__)


def build_shap_metadata(
    data: ShapPreparedData,
    result: ShapExplanationResult,
    importance: pd.DataFrame,
    customers: pd.DataFrame,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Build verified metadata for the SHAP artifact collection."""

    if not isinstance(data, ShapPreparedData):
        raise TypeError("Expected ShapPreparedData")

    if not isinstance(result, ShapExplanationResult):
        raise TypeError("Expected ShapExplanationResult")

    validate_shap_paths(paths)

    if data.customer_ids != result.customer_ids:
        raise ValueError("Customer alignment mismatch")

    if data.feature_names != result.feature_names:
        raise ValueError("Feature alignment mismatch")

    if not np.array_equal(
        data.probabilities,
        result.probabilities,
    ):
        raise ValueError("Probability alignment mismatch")

    if not np.array_equal(
        data.raw_scores,
        result.raw_scores,
    ):
        raise ValueError("Raw-score alignment mismatch")

    if not np.array_equal(
        data.transformed_features.to_numpy(
            dtype=np.float64
        ),
        result.feature_values,
    ):
        raise ValueError("Feature value alignment mismatch")

    expected_importance = calculate_global_importance(
        result
    )

    pd.testing.assert_frame_equal(
        importance.reset_index(drop=True),
        expected_importance,
    )

    expected_customers = select_representative_customers(
        result,
        data.threshold,
    )

    pd.testing.assert_frame_equal(
        customers.reset_index(drop=True),
        expected_customers,
    )

    config = load_config()

    settings = config["explainability"]["shap"]

    if (
        settings["evaluation_partition"] != "validation"
        or settings["positive_class"] != 1
        or settings["model_output"] != "raw"
        or settings["feature_perturbation"]
        != "tree_path_dependent"
    ):
        raise ValueError("Invalid SHAP configuration")

    selection = data.selection

    if (
        selection["model_name"] != "lightgbm"
        or selection["selection_status"] != "provisional"
    ):
        raise ValueError("Unexpected selected model")

    if selection["validation_customers"] != len(
        result.customer_ids
    ):
        raise ValueError("Validation customer count mismatch")

    if selection["threshold"] != data.threshold:
        raise ValueError("Selection threshold mismatch")

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    ).resolve()

    filename = selection["artifact_path"]

    if (
        not isinstance(filename, str)
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or Path(filename).suffix != ".joblib"
    ):
        raise ValueError("Invalid model artifact filename")

    model_path = (artifact_root / filename).resolve()

    if model_path.parent != artifact_root:
        raise ValueError("Invalid model artifact path")

    model_hash = calculate_file_hashes(
        [model_path]
    )[model_path]

    display_count = get_max_display(
        len(result.feature_names),
        settings["max_display"],
    )

    customer_count = len(result.customer_ids)
    feature_count = len(result.feature_names)

    values = result.values

    metadata = {
        "schema_version": "1.0.0",
        "project_version": config["project"]["version"],
        "model": {
            "model_name": selection["model_name"],
            "experiment_id": selection["experiment_id"],
            "selection_status": selection["selection_status"],
            "artifact_path": filename,
            "artifact_sha256": model_hash,
        },
        "explanation": {
            "algorithm": "TreeExplainer",
            "evaluation_partition": "validation",
            "positive_class": 1,
            "model_output": "raw",
            "contribution_unit": "log_odds",
            "feature_perturbation": (
                settings["feature_perturbation"]
            ),
            "classification_threshold": float(
                data.threshold
            ),
            "additivity_atol": float(
                settings["additivity_atol"]
            ),
            "additivity_rtol": float(
                settings["additivity_rtol"]
            ),
            "max_display": display_count,
        },
        "dataset": {
            "prediction_date": config["features"][
                "prediction_date"
            ],
            "customer_count": customer_count,
            "feature_count": feature_count,
            "local_record_count": (
                customer_count * feature_count
            ),
            "feature_names": list(result.feature_names),
            "model_feature_names": list(
                data.model_feature_names
            ),
        },
        "verification": {
            "max_additivity_error": float(
                result.max_additivity_error
            ),
            "max_probability_error": float(
                result.max_probability_error
            ),
            "model_retrained": False,
            "independent_test_evaluated": False,
        },
        "global_summary": {
            "nonzero_feature_count": int(
                (
                    importance["mean_absolute_shap"] > 0
                ).sum()
            ),
            "positive_contributions": int(
                (values > 0).sum()
            ),
            "negative_contributions": int(
                (values < 0).sum()
            ),
            "zero_contributions": int(
                (values == 0).sum()
            ),
            "top_features": importance.head(
                display_count
            ).to_dict(orient="records"),
        },
        "representative_customers": (
            customers.to_dict(orient="records")
        ),
        "representative_selection": {
            "low_risk": "Minimum churn probability",
            "high_risk": "Maximum churn probability",
            "borderline": (
                "Closest probability to classification "
                "threshold, excluding low and high risk"
            ),
            "tie_breaker": "Ascending customer ID",
        },
        "artifacts": {
            key: path.name
            for key, path in paths.items()
        },
        "dependencies": {
            package: version(package)
            for package in (
                "shap",
                "lightgbm",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "matplotlib",
            )
        },
        "limitations": [
            "Explanations describe model predictions, not causality.",
            "SHAP contributions are expressed in log-odds.",
            "The model selection remains provisional.",
            "Only the validation partition was explained.",
            "Zero contribution does not establish feature irrelevance.",
            "Correlated features can share attribution.",
            "Interactive browser rendering requires separate verification.",
        ],
    }

    logger.info(
        "Built SHAP metadata: %d customers, %d features",
        customer_count,
        feature_count,
    )

    return metadata
