"""Load and validate selected customer prediction models."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from api.schemas.metadata import (
    ClassificationMetrics,
    ClassifierMetadata,
    ModelMetadataResponse,
    RegressionMetrics,
    RegressorMetadata,
)
from api.schemas.prediction import MODEL_FEATURE_COLUMNS
from src.explainability.shap_dataset import (
    load_selected_model,
    validate_feature_names,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.models.prediction_verification import load_saved_model
from src.utils.config import get_project_path, load_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True, init=False)
class ModelRegistry:
    """Hold validated serving pipelines and model metadata."""

    churn_pipeline: Pipeline
    clv_pipeline: Pipeline
    _metadata: ModelMetadataResponse

    def __init__(
        self,
        churn_pipeline: Pipeline,
        clv_pipeline: Pipeline,
        metadata: ModelMetadataResponse,
    ) -> None:
        """Store serving pipelines and an isolated metadata snapshot."""
        object.__setattr__(self, "churn_pipeline", churn_pipeline)
        object.__setattr__(self, "clv_pipeline", clv_pipeline)
        object.__setattr__(self, "_metadata", metadata.model_copy(deep=True))

    @property
    def metadata(self) -> ModelMetadataResponse:
        """Return a defensive copy of the metadata snapshot."""
        return self.get_metadata()

    @property
    def churn_threshold(self) -> float:
        """Return the selected churn classification threshold."""

        return self._metadata.churn_model.threshold

    def get_metadata(self) -> ModelMetadataResponse:
        """Return a defensive copy of serving metadata."""

        return self._metadata.model_copy(deep=True)


def read_selection_metadata(
    path: Path,
    expected_stage: str,
) -> dict[str, Any]:
    """Read and validate a model selection document."""

    if not path.is_file():
        raise FileNotFoundError(path)

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(metadata, dict):
        raise ValueError("Invalid selection metadata")

    if metadata.get("schema_version") != "1.0":
        raise ValueError("Unsupported metadata schema version")

    if metadata.get("evaluation_stage") != expected_stage:
        raise ValueError("Unexpected evaluation stage")

    if metadata.get("selection_status") != "provisional":
        raise ValueError("Unexpected selection status")

    if metadata.get("evaluation_partition") != "validation":
        raise ValueError("Unexpected evaluation partition")

    if metadata.get("independent_test_evaluated") is not False:
        raise ValueError(
            "Unexpected independent test evaluation status"
        )

    return metadata


def get_selected_candidate(
    metadata: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    """Retrieve a provisional selected model candidate."""

    selected = metadata.get(key)

    if not isinstance(selected, dict):
        raise ValueError(f"Missing model candidate: {key}")

    if selected.get("selection_status") != "provisional":
        raise ValueError("Invalid candidate selection status")

    if (
        selected.get("validation_customers")
        != metadata.get("validation_customers")
    ):
        raise ValueError("Validation customer count mismatch")

    return selected


def resolve_model_artifact(
    artifact_root: Path,
    selected: dict[str, Any],
) -> Path:
    """Resolve a versioned artifact within the trusted directory."""

    filename = selected.get("artifact_path")
    model_name = selected.get("model_name")
    experiment_id = selected.get("experiment_id")

    if (
        not isinstance(filename, str)
        or not isinstance(model_name, str)
        or not isinstance(experiment_id, str)
        or not model_name
        or not experiment_id
    ):
        raise ValueError("Invalid model artifact metadata")

    if (
        "/" in filename
        or "\\" in filename
        or ":" in filename
        or Path(filename).name != filename
    ):
        raise ValueError("Invalid model artifact filename")

    expected_filename = (
        f"{model_name}_{experiment_id}.joblib"
    )

    if filename != expected_filename:
        raise ValueError("Expected versioned model artifact")

    root = artifact_root.resolve()
    path = (root / filename).resolve()

    if path.parent != root:
        raise ValueError("Artifact escapes model directory")

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def validate_pipeline(
    pipeline: Any,
) -> tuple[str, ...]:
    """Validate fitted preprocessing and input feature alignment."""

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected sklearn Pipeline")

    if list(pipeline.named_steps) != [
        "preprocessing",
        "model",
    ]:
        raise ValueError("Unexpected model pipeline structure")

    preprocessing = pipeline.named_steps["preprocessing"]
    estimator = pipeline.named_steps["model"]

    if not isinstance(preprocessing, Pipeline):
        raise TypeError("Expected preprocessing Pipeline")

    if list(preprocessing.named_steps) != [
        "engagement",
        "columns",
    ]:
        raise ValueError("Unexpected preprocessing structure")

    engagement = preprocessing.named_steps["engagement"]
    columns = preprocessing.named_steps["columns"]

    check_is_fitted(
        engagement,
        [
            "reference_",
            "weights_",
            "feature_names_in_",
        ],
    )

    check_is_fitted(columns)
    check_is_fitted(estimator)

    if tuple(engagement.feature_names_in_) != MODEL_FEATURE_COLUMNS:
        raise ValueError("Model input feature order mismatch")

    if engagement.n_features_in_ != len(MODEL_FEATURE_COLUMNS):
        raise ValueError("Model input feature count mismatch")

    if tuple(columns.feature_names_in_) != MODEL_FEATURE_COLUMNS:
        raise ValueError("Column transformer feature mismatch")

    transformed_names = tuple(
        str(name)
        for name in columns.get_feature_names_out()
    )

    if (
        not transformed_names
        or len(set(transformed_names))
        != len(transformed_names)
    ):
        raise ValueError("Invalid transformed feature names")

    if estimator.n_features_in_ != len(transformed_names):
        raise ValueError("Estimator feature count mismatch")

    return transformed_names


def validate_churn_pipeline(
    pipeline: Pipeline,
) -> None:
    """Validate the selected LightGBM serving pipeline."""

    transformed_names = validate_pipeline(pipeline)

    classifier = pipeline.named_steps["model"]

    if not callable(
        getattr(pipeline, "predict_proba", None)
    ):
        raise TypeError("Classifier probabilities unavailable")

    if not np.array_equal(
        classifier.classes_,
        np.array([0, 1]),
    ):
        raise ValueError("Unexpected classifier classes")

    validate_feature_names(
        list(transformed_names),
        classifier.booster_.feature_name(),
    )


def validate_clv_pipeline(
    pipeline: Any,
    expected_algorithm: str,
) -> None:
    """Validate the selected CLV regression pipeline."""

    transformed_names = validate_pipeline(pipeline)

    estimator = pipeline.named_steps["model"]

    if not isinstance(estimator, ExtraTreesRegressor):
        raise TypeError("Expected ExtraTreesRegressor")

    if type(estimator).__name__ != expected_algorithm:
        raise ValueError("CLV estimator identity mismatch")

    estimator_names = getattr(
        estimator,
        "feature_names_in_",
        None,
    )

    if (
        estimator_names is not None
        and tuple(estimator_names) != transformed_names
    ):
        raise ValueError("CLV transformed feature mismatch")


def build_model_metadata(
    churn_document: dict[str, Any],
    clv_document: dict[str, Any],
) -> ModelMetadataResponse:
    """Convert saved experiment metadata into the API contract."""

    churn = get_selected_candidate(
        churn_document,
        "selected_classifier",
    )

    clv = get_selected_candidate(
        clv_document,
        "selected_regressor",
    )

    if churn["model_name"] != "lightgbm":
        raise ValueError("Unexpected selected churn model")

    if clv["model_name"] != "clv_regression":
        raise ValueError("Unexpected selected CLV model")

    if (
        churn["validation_customers"]
        != clv["validation_customers"]
    ):
        raise ValueError("Selected model validation counts differ")

    if churn["random_seed"] != clv["random_seed"]:
        raise ValueError("Selected model random seeds differ")

    churn_cv = churn["cross_validation"]
    clv_cv = clv["cross_validation"]

    # R-squared can be negative but cannot exceed one.
    if (
        clv["metrics"]["r2"] > 1
        or clv_cv["r2_mean"] > 1
    ):
        raise ValueError("Invalid R-squared metric")

    churn_metadata = ClassifierMetadata(
        model_name=churn["model_name"],
        experiment_id=churn["experiment_id"],
        artifact_filename=churn["artifact_path"],
        selection_status=churn["selection_status"],
        evaluation_partition=churn_document[
            "evaluation_partition"
        ],
        threshold=churn["threshold"],
        validation_customers=churn["validation_customers"],
        metrics=ClassificationMetrics.model_validate(
            churn["metrics"]
        ),
        cv_roc_auc_mean=churn_cv["roc_auc_mean"],
        cv_roc_auc_std=churn_cv["roc_auc_std"],
        validation_targets_met=churn["validation_targets_met"],
        cv_target_met=churn_cv["roc_auc_target_met"],
    )

    clv_metadata = RegressorMetadata(
        model_name=clv["model_name"],
        algorithm=clv["parameters"]["algorithm"],
        experiment_id=clv["experiment_id"],
        artifact_filename=clv["artifact_path"],
        selection_status=clv["selection_status"],
        evaluation_partition=clv_document[
            "evaluation_partition"
        ],
        validation_customers=clv["validation_customers"],
        metrics=RegressionMetrics.model_validate(
            clv["metrics"]
        ),
        cv_r2_mean=clv_cv["r2_mean"],
        cv_r2_std=clv_cv["r2_std"],
        validation_targets_met=clv["validation_targets_met"],
        cv_target_met=clv_cv["target_met"],
    )

    limitations = list(churn_document["limitations"])

    if not clv_metadata.cv_target_met:
        limitations.append(
            "Selected CLV regressor mean cross-validation "
            "R-squared is below the configured target."
        )

    return ModelMetadataResponse(
        churn_model=churn_metadata,
        clv_model=clv_metadata,
        feature_count=len(MODEL_FEATURE_COLUMNS),
        feature_names=list(MODEL_FEATURE_COLUMNS),
        independent_test_evaluated=False,
        limitations=list(dict.fromkeys(limitations)),
    )


def load_model_registry(
    artifact_root: Path | None = None,
) -> ModelRegistry:
    """Load selected fitted models without modifying artifacts."""

    if artifact_root is None:
        config = load_config()

        artifact_root = get_project_path(
            config["paths"]["model_artifacts"]
        )

    artifact_root = artifact_root.resolve()

    churn_path = (
        artifact_root
        / "ann"
        / "churn_model_selection.json"
    )

    clv_path = (
        artifact_root
        / "evaluation"
        / "classical_model_selection.json"
    )

    metadata_hashes = calculate_file_hashes(
        [churn_path, clv_path]
    )

    churn_document = read_selection_metadata(
        churn_path,
        "classical_vs_ann",
    )

    clv_document = read_selection_metadata(
        clv_path,
        "classical_ml",
    )

    metadata = build_model_metadata(
        churn_document,
        clv_document,
    )

    churn_selected = get_selected_candidate(
        churn_document,
        "selected_classifier",
    )

    clv_selected = get_selected_candidate(
        clv_document,
        "selected_regressor",
    )

    churn_artifact = resolve_model_artifact(
        artifact_root,
        churn_selected,
    )

    clv_artifact = resolve_model_artifact(
        artifact_root,
        clv_selected,
    )

    protected = {
        **metadata_hashes,
        **calculate_file_hashes(
            [churn_artifact, clv_artifact]
        ),
    }

    try:
        logger.info("Loading selected serving models")

        churn_pipeline, loaded_selection = load_selected_model(
            artifact_root
        )

        if loaded_selection != churn_selected:
            raise ValueError("Churn selection metadata changed")

        clv_pipeline = load_saved_model(
            artifact_root,
            clv_artifact.name,
        )

        validate_churn_pipeline(churn_pipeline)

        validate_clv_pipeline(
            clv_pipeline,
            metadata.clv_model.algorithm,
        )

        registry = ModelRegistry(
            churn_pipeline=churn_pipeline,
            clv_pipeline=clv_pipeline,
            metadata=metadata,
        )

        logger.info(
            "Model registry ready: churn=%s | clv=%s | features=%d",
            metadata.churn_model.model_name,
            metadata.clv_model.algorithm,
            metadata.feature_count,
        )

        return registry

    finally:
        verify_file_integrity(protected)
