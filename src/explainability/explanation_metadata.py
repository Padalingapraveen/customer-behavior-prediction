"""Build reproducible metadata for LIME and PDP explanations."""

import json
import logging

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from src.explainability.explanation_persistence import (
    validate_explanation_paths,
)
from src.explainability.lime_dataset import (
    LimePreparedData,
    verify_feature_roundtrip,
)
from src.explainability.lime_engine import (
    LimeCustomerExplanation,
    LimeSettings,
    get_lime_settings,
)
from src.explainability.lime_comparison import (
    CustomerExplanationComparison,
    compare_all_customers,
    summarize_comparisons,
)
from src.explainability.pdp_engine import (
    PDPFeatureResult,
    PDPSettings,
    get_pdp_settings,
    validate_pdp_data,
    summarize_pdp_results,
)
from src.explainability.shap_dataset import ShapPreparedData
from src.explainability.shap_engine import ShapExplanationResult
from src.explainability.shap_customers import (
    select_representative_customers,
)
from src.models.evaluation_pipeline import calculate_file_hashes
from src.utils.config import get_project_path, load_config


logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"


def validate_metadata(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Verify that metadata supports strict JSON serialization."""

    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("Metadata must be a nonempty dictionary")

    serialized = json.dumps(
        metadata,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
    )

    return json.loads(serialized)


def get_dependency_versions(
    packages: tuple[str, ...],
) -> dict[str, str]:
    """Return installed dependency versions."""

    return {
        package: version(package)
        for package in packages
    }


def build_model_metadata(
    data: ShapPreparedData,
) -> dict[str, Any]:
    """Build metadata for the existing selected model."""

    if not isinstance(data, ShapPreparedData):
        raise TypeError("Expected ShapPreparedData")

    selection = data.selection

    if selection["model_name"] != "lightgbm":
        raise ValueError("Unexpected selected model")

    if selection["selection_status"] != "provisional":
        raise ValueError("Unexpected model selection status")

    if selection["validation_customers"] != len(
        data.customer_ids
    ):
        raise ValueError("Validation customer count mismatch")

    if selection["threshold"] != data.threshold:
        raise ValueError("Classification threshold mismatch")

    if not np.isfinite(data.threshold):
        raise ValueError("Non-finite classification threshold")

    if not 0 < data.threshold < 1:
        raise ValueError("Invalid classification threshold")

    experiment_id = selection["experiment_id"]

    if (
        not isinstance(experiment_id, str)
        or not experiment_id.strip()
    ):
        raise ValueError("Invalid experiment identifier")

    filename = selection["artifact_path"]

    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or Path(filename).suffix != ".joblib"
    ):
        raise ValueError("Invalid model artifact filename")

    config = load_config()

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    ).resolve()

    model_path = (
        artifact_root / filename
    ).resolve()

    if model_path.parent != artifact_root:
        raise ValueError("Invalid model artifact path")

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    model_hash = calculate_file_hashes(
        [model_path]
    )[model_path]

    return {
        "model_name": selection["model_name"],
        "experiment_id": experiment_id,
        "selection_status": selection["selection_status"],
        "artifact_path": filename,
        "artifact_sha256": model_hash,
    }


def validate_shap_alignment(
    data: ShapPreparedData,
    result: ShapExplanationResult,
) -> None:
    """Verify that SHAP results belong to the prepared dataset."""

    if not isinstance(result, ShapExplanationResult):
        raise TypeError("Expected ShapExplanationResult")

    if data.customer_ids != result.customer_ids:
        raise ValueError("SHAP customer alignment mismatch")

    if data.feature_names != result.feature_names:
        raise ValueError("SHAP feature alignment mismatch")

    if not np.array_equal(
        data.probabilities,
        result.probabilities,
    ):
        raise ValueError("SHAP probability alignment mismatch")

    if not np.array_equal(
        data.raw_scores,
        result.raw_scores,
    ):
        raise ValueError("SHAP raw-score alignment mismatch")

    if not np.array_equal(
        data.transformed_features.to_numpy(
            dtype=np.float64
        ),
        result.feature_values,
    ):
        raise ValueError("SHAP feature value alignment mismatch")


def validate_lime_metadata_inputs(
    data: LimePreparedData,
    shap_result: ShapExplanationResult,
    results: tuple[LimeCustomerExplanation, ...],
    comparisons: tuple[CustomerExplanationComparison, ...],
    settings: LimeSettings,
) -> None:
    """Validate LIME results before metadata generation."""

    if not isinstance(data, LimePreparedData):
        raise TypeError("Expected LimePreparedData")

    feature_count = len(
        data.schema.compact_feature_names
    )

    if settings != get_lime_settings(feature_count):
        raise ValueError("LIME configuration mismatch")

    validate_shap_alignment(
        data.shap_data,
        shap_result,
    )

    if data.schema.feature_names != data.shap_data.feature_names:
        raise ValueError("LIME feature schema mismatch")

    training_count = len(data.training_customer_ids)

    validation_count = len(
        data.shap_data.customer_ids
    )

    if training_count < 2 or validation_count == 0:
        raise ValueError("Insufficient explanation data")

    if data.training_reference.shape != (
        training_count,
        feature_count,
    ):
        raise ValueError("Training reference shape mismatch")

    if data.validation_features.shape != (
        validation_count,
        feature_count,
    ):
        raise ValueError("Validation feature shape mismatch")

    if not np.isfinite(data.training_reference).all():
        raise ValueError("Non-finite training reference")

    if not np.isfinite(data.validation_features).all():
        raise ValueError("Non-finite validation features")

    if len(set(data.training_customer_ids)) != training_count:
        raise ValueError("Duplicate training customers")

    if not set(data.training_customer_ids).isdisjoint(
        data.shap_data.customer_ids
    ):
        raise ValueError("Training and validation overlap")

    verify_feature_roundtrip(
        data.shap_data.transformed_features,
        data.validation_features,
        data.schema,
    )

    representatives = select_representative_customers(
        shap_result,
        data.shap_data.threshold,
    )

    expected = tuple(
        (
            str(row.risk_type),
            int(row.customer_id),
        )
        for row in representatives.itertuples(index=False)
    )

    actual = tuple(
        (
            result.risk_type,
            result.customer_id,
        )
        for result in results
    )

    if actual != expected:
        raise ValueError("Representative customer mismatch")

    for result in results:

        if result.threshold != data.shap_data.threshold:
            raise ValueError("LIME threshold mismatch")

        if result.num_samples != settings.num_samples:
            raise ValueError("LIME sample count mismatch")

        if not 1 <= len(result.contributions) <= settings.num_features:
            raise ValueError("LIME contribution count mismatch")

        metrics = [
            result.churn_probability,
            result.local_prediction,
            result.intercept,
            result.fidelity_r2,
            result.approximation_error,
            result.reconstruction_error,
        ]

        if not np.isfinite(metrics).all():
            raise ValueError("Non-finite LIME metrics")

        if result.fidelity_r2 > 1.0 + 1e-12:
            raise ValueError("Invalid LIME fidelity")

        if not 0 <= result.reconstruction_error <= 1e-10:
            raise ValueError("Invalid reconstruction error")

        if not np.isclose(
            result.approximation_error,
            abs(
                result.churn_probability
                - result.local_prediction
            ),
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Approximation error mismatch")

        reconstructed = (
            result.intercept
            + sum(
                item.weight
                for item in result.contributions
            )
        )

        if not np.isclose(
            reconstructed,
            result.local_prediction,
            atol=1e-10,
            rtol=0,
        ):
            raise ValueError("Local reconstruction mismatch")

        if result.predicted_class != int(
            result.churn_probability >= result.threshold
        ):
            raise ValueError("Model classification mismatch")

        if result.local_predicted_class != int(
            result.local_prediction >= result.threshold
        ):
            raise ValueError("Surrogate classification mismatch")

        if result.classification_agreement != (
            result.predicted_class
            == result.local_predicted_class
        ):
            raise ValueError("Classification agreement mismatch")

    expected_comparisons = compare_all_customers(
        shap_result,
        results,
        data.schema,
        settings.num_features,
    )

    if comparisons != expected_comparisons:
        raise ValueError("SHAP-LIME comparison mismatch")


def build_lime_metadata(
    data: LimePreparedData,
    shap_result: ShapExplanationResult,
    results: tuple[LimeCustomerExplanation, ...],
    comparisons: tuple[CustomerExplanationComparison, ...],
    settings: LimeSettings,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Build reproducible metadata for local LIME explanations."""

    validate_explanation_paths(paths)

    validate_lime_metadata_inputs(
        data,
        shap_result,
        results,
        comparisons,
        settings,
    )

    config = load_config()

    schema = data.schema

    compact_probabilities = data.predict_proba(
        data.validation_features
    )[:, 1]

    probability_error = float(
        np.max(
            np.abs(
                compact_probabilities
                - data.shap_data.probabilities
            )
        )
    )

    if probability_error > 1e-12:
        raise ValueError("Compact probability mismatch")

    comparison_summary = summarize_comparisons(
        comparisons
    )

    customer_summaries = []

    for result, comparison in zip(
        results,
        comparisons,
    ):

        customer = asdict(result)

        customer.pop("contributions")

        customer["contribution_count"] = len(
            result.contributions
        )

        customer["surrogate_output_in_probability_range"] = (
            0 <= result.local_prediction <= 1
        )

        comparative_metrics = asdict(comparison)

        comparative_metrics.pop("features")

        customer["comparison"] = comparative_metrics

        customer_summaries.append(customer)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "project_version": config["project"]["version"],
        "model": build_model_metadata(
            data.shap_data
        ),
        "explanation": {
            "algorithm": "LimeTabularExplainer",
            "mode": "classification",
            "reference_partition": "train",
            "evaluation_partition": "validation",
            "classification_threshold": float(
                data.shap_data.threshold
            ),
            "contribution_unit": (
                "local_probability_surrogate_weight"
            ),
            **asdict(settings),
        },
        "dataset": {
            "prediction_date": config["features"][
                "prediction_date"
            ],
            "training_customer_count": len(
                data.training_customer_ids
            ),
            "validation_customer_count": len(
                data.shap_data.customer_ids
            ),
            "explained_customer_count": len(results),
            "model_feature_count": len(
                schema.feature_names
            ),
            "compact_feature_count": len(
                schema.compact_feature_names
            ),
            "numeric_feature_count": len(
                schema.numeric_features
            ),
            "country_indicator_count": len(
                schema.country_features
            ),
            "model_feature_names": list(
                schema.feature_names
            ),
            "compact_feature_names": list(
                schema.compact_feature_names
            ),
            "categorical_feature_index": (
                schema.country_index
            ),
            "country_names": list(
                schema.country_names
            ),
            "training_unknown_country_count": int(
                (
                    data.training_reference[
                        :, schema.country_index
                    ] == 0
                ).sum()
            ),
            "validation_unknown_country_count": int(
                (
                    data.validation_features[
                        :, schema.country_index
                    ] == 0
                ).sum()
            ),
        },
        "verification": {
            "training_validation_overlap_count": 0,
            "validation_feature_roundtrip_verified": True,
            "max_compact_probability_error": (
                probability_error
            ),
            "max_local_reconstruction_error": max(
                result.reconstruction_error
                for result in results
            ),
            "total_perturbation_samples": sum(
                result.num_samples
                for result in results
            ),
            "model_retrained": False,
            "independent_test_evaluated": False,
        },
        "summary": {
            "customer_count": len(results),
            "mean_fidelity_r2": float(
                np.mean([
                    result.fidelity_r2
                    for result in results
                ])
            ),
            "minimum_fidelity_r2": min(
                result.fidelity_r2
                for result in results
            ),
            "maximum_fidelity_r2": max(
                result.fidelity_r2
                for result in results
            ),
            "mean_approximation_error": float(
                np.mean([
                    result.approximation_error
                    for result in results
                ])
            ),
            "maximum_approximation_error": max(
                result.approximation_error
                for result in results
            ),
            "classification_agreement_count": sum(
                result.classification_agreement
                for result in results
            ),
            "classification_disagreement_count": sum(
                not result.classification_agreement
                for result in results
            ),
            "classification_disagreement_customers": [
                result.customer_id
                for result in results
                if not result.classification_agreement
            ],
            "out_of_range_surrogate_count": sum(
                not 0 <= result.local_prediction <= 1
                for result in results
            ),
        },
        "comparison": {
            "shap_contribution_unit": "log_odds",
            "lime_contribution_unit": (
                "local_probability_surrogate_weight"
            ),
            "feature_alignment": (
                "Country indicator SHAP contributions "
                "are summed into one country feature."
            ),
            "top_k": settings.num_features,
            "comparison_method": (
                "Feature overlap, Jaccard similarity, "
                "direction agreement and Spearman "
                "rank correlation."
            ),
            "summary": comparison_summary,
        },
        "representative_customers": customer_summaries,
        "artifacts": {
            key: paths[key].name
            for key in (
                "lime_explanations",
                "lime_comparison",
                "lime_metadata",
            )
        },
        "dependencies": get_dependency_versions(
            (
                "lime",
                "shap",
                "lightgbm",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
            )
        ),
        "limitations": [
            (
                "LIME is a local approximation of model "
                "behavior, not an exact explanation."
            ),
            (
                "Local fidelity and approximation errors "
                "must be considered for each customer."
            ),
            (
                "The local surrogate can disagree with "
                "the selected model classification."
            ),
            (
                "Linear surrogate outputs may fall "
                "outside the probability range."
            ),
            (
                "SHAP and LIME contribution magnitudes "
                "are not directly comparable."
            ),
            (
                "Country is represented as a single "
                "categorical feature during perturbation."
            ),
            (
                "Independent numerical perturbations "
                "can produce unrealistic combinations "
                "of correlated and derived features."
            ),
            (
                "Continuous discretization limits the "
                "effect of sample_around_instance."
            ),
            (
                "Three representative customers do not "
                "establish population-wide agreement."
            ),
            (
                "Explanations describe model behavior "
                "rather than causal relationships."
            ),
            "The model selection remains provisional.",
            "The independent test partition remains reserved.",
        ],
    }

    validated = validate_metadata(metadata)

    logger.info(
        "Built LIME metadata: customers=%d samples=%d",
        len(results),
        validated["verification"][
            "total_perturbation_samples"
        ],
    )

    return validated


def build_pdp_metadata(
    data: ShapPreparedData,
    results: tuple[PDPFeatureResult, ...],
    settings: PDPSettings,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Build reproducible partial dependence metadata."""

    if not isinstance(data, ShapPreparedData):
        raise TypeError("Expected ShapPreparedData")

    validate_explanation_paths(paths)

    if settings != get_pdp_settings():
        raise ValueError("PDP configuration mismatch")

    baseline = validate_pdp_data(
        data,
        settings,
    )

    summary = summarize_pdp_results(results)

    if tuple(
        result.feature
        for result in results
    ) != settings.features:
        raise ValueError("PDP feature ordering mismatch")

    for result in results:

        if result.customer_count != len(data.customer_ids):
            raise ValueError("PDP customer count mismatch")

        if not np.isclose(
            result.baseline_probability,
            baseline,
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("PDP baseline mismatch")

        if len(result.grid_values) > settings.grid_resolution:
            raise ValueError("PDP grid resolution mismatch")

        if result.max_verification_error > 1e-12:
            raise ValueError("PDP numerical verification failed")

    config = load_config()

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "project_version": config["project"]["version"],
        "model": build_model_metadata(data),
        "explanation": {
            "algorithm": "partial_dependence",
            "implementation": (
                "sklearn.inspection.partial_dependence"
            ),
            "kind": "average",
            "response_method": "predict_proba",
            "feature_space": "transformed_model_features",
            "output_unit": "average_churn_probability",
            "classification_threshold": float(
                data.threshold
            ),
            **asdict(settings),
        },
        "dataset": {
            "prediction_date": config["features"][
                "prediction_date"
            ],
            "customer_count": len(data.customer_ids),
            "model_feature_count": len(
                data.feature_names
            ),
            "model_feature_names": list(
                data.feature_names
            ),
            "selected_feature_count": len(
                settings.features
            ),
            "selected_features": list(
                settings.features
            ),
        },
        "summary": summary,
        "verification": {
            "baseline_probability": baseline,
            "manual_probability_comparison": True,
            "max_verification_error": summary[
                "max_verification_error"
            ],
            "verification_atol": 1e-12,
            "verification_rtol": 0.0,
            "model_retrained": False,
            "independent_test_evaluated": False,
        },
        "artifacts": {
            key: paths[key].name
            for key in (
                "pdp_values",
                "pdp_plot",
                "pdp_metadata",
            )
        },
        "dependencies": get_dependency_versions(
            (
                "lightgbm",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "matplotlib",
            )
        ),
        "limitations": [
            (
                "Partial dependence describes average "
                "model responses, not causal effects."
            ),
            (
                "Individual customer responses may "
                "differ from average predictions."
            ),
            (
                "Correlated features can create "
                "unrealistic feature combinations."
            ),
            (
                "Engagement is a derived feature. "
                "Varying it independently can break "
                "relationships with its source features."
            ),
            (
                "Analysis operates in transformed "
                "feature space without recomputing "
                "derived features."
            ),
            (
                "The percentile grid does not "
                "necessarily cover extreme observations."
            ),
            (
                "Grid points may be fewer than the "
                "configured resolution when a feature "
                "has limited unique values."
            ),
            (
                "Results use validation customers "
                "from a single historical prediction date."
            ),
            "The model selection remains provisional.",
            "The independent test partition remains reserved.",
        ],
    }

    validated = validate_metadata(metadata)

    logger.info(
        "Built PDP metadata: features=%d grid_points=%d",
        summary["feature_count"],
        summary["total_grid_points"],
    )

    return validated