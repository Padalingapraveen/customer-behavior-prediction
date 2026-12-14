"""Unit tests for the serving model registry."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

from api import model_registry as registry
from api.schemas.prediction import MODEL_FEATURE_COLUMNS


@pytest.fixture
def churn_document() -> dict:
    """Return valid churn selection metadata."""

    return {
        "schema_version": "1.0",
        "evaluation_stage": "classical_vs_ann",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "independent_test_evaluated": False,
        "validation_customers": 784,
        "limitations": [
            "Independent test evaluation is pending."
        ],
        "selected_classifier": {
            "model_name": "lightgbm",
            "experiment_id": "churn123",
            "artifact_path": "lightgbm_churn123.joblib",
            "selection_status": "provisional",
            "validation_customers": 784,
            "random_seed": 42,
            "threshold": 0.5,
            "metrics": {
                "accuracy": 0.75,
                "precision": 0.75,
                "recall": 0.84,
                "f1_score": 0.79,
                "roc_auc": 0.81,
                "specificity": 0.63,
            },
            "cross_validation": {
                "roc_auc_mean": 0.79,
                "roc_auc_std": 0.014,
                "roc_auc_target_met": False,
            },
            "validation_targets_met": True,
        },
    }


@pytest.fixture
def clv_document() -> dict:
    """Return valid CLV selection metadata."""

    return {
        "schema_version": "1.0",
        "evaluation_stage": "classical_ml",
        "selection_status": "provisional",
        "evaluation_partition": "validation",
        "independent_test_evaluated": False,
        "validation_customers": 784,
        "limitations": [
            "Independent test evaluation is pending."
        ],
        "selected_regressor": {
            "model_name": "clv_regression",
            "experiment_id": "clv123",
            "artifact_path": "clv_regression_clv123.joblib",
            "selection_status": "provisional",
            "validation_customers": 784,
            "random_seed": 42,
            "metrics": {
                "mae": 465.0,
                "rmse": 2993.0,
                "r2": 0.66,
            },
            "cross_validation": {
                "r2_mean": 0.50,
                "r2_std": 0.04,
                "target_met": False,
            },
            "parameters": {
                "algorithm": "ExtraTreesRegressor",
            },
            "validation_targets_met": True,
        },
    }


@pytest.fixture
def artifact_root(
    tmp_path: Path,
    churn_document: dict,
    clv_document: dict,
) -> Path:
    """Create temporary selection documents and artifact placeholders."""

    ann = tmp_path / "ann"
    evaluation = tmp_path / "evaluation"

    ann.mkdir()
    evaluation.mkdir()

    (ann / "churn_model_selection.json").write_text(
        json.dumps(churn_document),
        encoding="utf-8",
    )

    (evaluation / "classical_model_selection.json").write_text(
        json.dumps(clv_document),
        encoding="utf-8",
    )

    for filename in (
        "lightgbm_churn123.joblib",
        "clv_regression_clv123.joblib",
    ):
        (tmp_path / filename).write_bytes(
            b"temporary-test-artifact"
        )

    return tmp_path


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> Pipeline:
    """Create a mocked fitted pipeline contract."""

    monkeypatch.setattr(
        registry,
        "check_is_fitted",
        MagicMock(),
    )

    engagement = MagicMock()

    engagement.feature_names_in_ = np.asarray(
        MODEL_FEATURE_COLUMNS
    )

    engagement.n_features_in_ = 21

    columns = MagicMock()

    columns.feature_names_in_ = np.asarray(
        MODEL_FEATURE_COLUMNS
    )

    columns.get_feature_names_out.return_value = np.asarray(
        ["numeric__recency_days", "country__United Kingdom"]
    )

    estimator = MagicMock()

    estimator.n_features_in_ = 2
    estimator.classes_ = np.asarray([0, 1])

    estimator.booster_.feature_name.return_value = [
        "numeric__recency_days",
        "country__United_Kingdom",
    ]

    preprocessing = Pipeline([
        ("engagement", engagement),
        ("columns", columns),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator),
    ])


def test_read_selection_metadata(
    artifact_root: Path,
    churn_document: dict,
) -> None:
    """Read valid selection metadata."""

    result = registry.read_selection_metadata(
        artifact_root / "ann/churn_model_selection.json",
        "classical_vs_ann",
    )

    assert result == churn_document


def test_missing_metadata(tmp_path: Path) -> None:
    """Reject missing metadata files."""

    with pytest.raises(FileNotFoundError):
        registry.read_selection_metadata(
            tmp_path / "missing.json",
            "classical_vs_ann",
        )


def test_invalid_json(tmp_path: Path) -> None:
    """Reject malformed JSON."""

    path = tmp_path / "invalid.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        registry.read_selection_metadata(
            path,
            "classical_vs_ann",
        )


def test_non_mapping_metadata(tmp_path: Path) -> None:
    """Reject non-object metadata."""

    path = tmp_path / "invalid.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError):
        registry.read_selection_metadata(
            path,
            "classical_vs_ann",
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema_version", "2.0"),
        ("evaluation_stage", "unknown"),
        ("selection_status", "final"),
        ("evaluation_partition", "test"),
        ("independent_test_evaluated", True),
        ("independent_test_evaluated", 0),
        ("independent_test_evaluated", None),
    ],
)
def test_invalid_document_fields(
    tmp_path: Path,
    churn_document: dict,
    key: str,
    value: object,
) -> None:
    """Reject incompatible metadata document fields."""

    churn_document[key] = value

    path = tmp_path / "selection.json"

    path.write_text(
        json.dumps(churn_document),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        registry.read_selection_metadata(
            path,
            "classical_vs_ann",
        )


def test_get_selected_candidate(
    churn_document: dict,
) -> None:
    """Retrieve the selected classifier."""

    selected = registry.get_selected_candidate(
        churn_document,
        "selected_classifier",
    )

    assert selected["model_name"] == "lightgbm"


@pytest.mark.parametrize("value", [None, [], "invalid", 10])
def test_invalid_candidate(
    churn_document: dict,
    value: object,
) -> None:
    """Reject invalid candidate structures."""

    churn_document["selected_classifier"] = value

    with pytest.raises(ValueError):
        registry.get_selected_candidate(
            churn_document,
            "selected_classifier",
        )


def test_candidate_status(churn_document: dict) -> None:
    """Reject unexpected candidate selection status."""

    churn_document["selected_classifier"][
        "selection_status"
    ] = "final"

    with pytest.raises(ValueError):
        registry.get_selected_candidate(
            churn_document,
            "selected_classifier",
        )


def test_candidate_count(churn_document: dict) -> None:
    """Reject inconsistent validation counts."""

    churn_document["selected_classifier"][
        "validation_customers"
    ] = 100

    with pytest.raises(ValueError):
        registry.get_selected_candidate(
            churn_document,
            "selected_classifier",
        )


def test_resolve_artifact(
    artifact_root: Path,
    churn_document: dict,
) -> None:
    """Resolve the exact versioned artifact."""

    path = registry.resolve_model_artifact(
        artifact_root,
        churn_document["selected_classifier"],
    )

    assert path == (
        artifact_root / "lightgbm_churn123.joblib"
    ).resolve()


@pytest.mark.parametrize(
    "filename",
    [
        "../model.joblib",
        "folder/model.joblib",
        "folder\\model.joblib",
        "C:\\model.joblib",
        "lightgbm.joblib",
        "lightgbm_other.joblib",
        "lightgbm_churn123.pkl",
        "",
        None,
        123,
    ],
)
def test_invalid_artifact_filename(
    artifact_root: Path,
    churn_document: dict,
    filename: object,
) -> None:
    """Reject unsafe or unversioned artifact filenames."""

    selected = churn_document["selected_classifier"]
    selected["artifact_path"] = filename

    with pytest.raises(ValueError):
        registry.resolve_model_artifact(
            artifact_root,
            selected,
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model_name", None),
        ("model_name", ""),
        ("experiment_id", None),
        ("experiment_id", ""),
    ],
)
def test_invalid_artifact_identity(
    artifact_root: Path,
    churn_document: dict,
    key: str,
    value: object,
) -> None:
    """Reject invalid model identity fields."""

    selected = churn_document["selected_classifier"]
    selected[key] = value

    with pytest.raises(ValueError):
        registry.resolve_model_artifact(
            artifact_root,
            selected,
        )


def test_missing_artifact(
    tmp_path: Path,
    churn_document: dict,
) -> None:
    """Reject missing versioned artifacts."""

    with pytest.raises(FileNotFoundError):
        registry.resolve_model_artifact(
            tmp_path,
            churn_document["selected_classifier"],
        )


def test_valid_pipeline(pipeline: Pipeline) -> None:
    """Accept aligned fitted preprocessing."""

    names = registry.validate_pipeline(pipeline)

    assert names == (
        "numeric__recency_days",
        "country__United Kingdom",
    )


def test_invalid_pipeline_type() -> None:
    """Reject non-pipeline artifacts."""

    with pytest.raises(TypeError):
        registry.validate_pipeline(object())


def test_invalid_pipeline_steps() -> None:
    """Reject unexpected model pipeline steps."""

    pipeline = Pipeline([
        ("model", MagicMock()),
    ])

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


def test_invalid_preprocessing_type() -> None:
    """Reject non-pipeline preprocessing."""

    pipeline = Pipeline([
        ("preprocessing", MagicMock()),
        ("model", MagicMock()),
    ])

    with pytest.raises(TypeError):
        registry.validate_pipeline(pipeline)


def test_invalid_preprocessing_steps() -> None:
    """Reject unexpected preprocessing steps."""

    pipeline = Pipeline([
        (
            "preprocessing",
            Pipeline([("columns", MagicMock())]),
        ),
        ("model", MagicMock()),
    ])

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


def test_invalid_engagement_order(
    pipeline: Pipeline,
) -> None:
    """Reject incorrect raw predictor ordering."""

    engagement = pipeline.named_steps[
        "preprocessing"
    ].named_steps["engagement"]

    engagement.feature_names_in_ = np.asarray(
        MODEL_FEATURE_COLUMNS[::-1]
    )

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


def test_invalid_engagement_count(
    pipeline: Pipeline,
) -> None:
    """Reject incorrect raw predictor counts."""

    engagement = pipeline.named_steps[
        "preprocessing"
    ].named_steps["engagement"]

    engagement.n_features_in_ = 20

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


def test_invalid_column_order(
    pipeline: Pipeline,
) -> None:
    """Reject inconsistent column transformer ordering."""

    columns = pipeline.named_steps[
        "preprocessing"
    ].named_steps["columns"]

    columns.feature_names_in_ = np.asarray(
        MODEL_FEATURE_COLUMNS[::-1]
    )

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


@pytest.mark.parametrize(
    "names",
    [
        [],
        ["duplicate", "duplicate"],
    ],
)
def test_invalid_transformed_names(
    pipeline: Pipeline,
    names: list[str],
) -> None:
    """Reject empty or duplicate transformed features."""

    columns = pipeline.named_steps[
        "preprocessing"
    ].named_steps["columns"]

    columns.get_feature_names_out.return_value = names

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


def test_invalid_estimator_count(
    pipeline: Pipeline,
) -> None:
    """Reject incompatible estimator feature counts."""

    pipeline.named_steps["model"].n_features_in_ = 3

    with pytest.raises(ValueError):
        registry.validate_pipeline(pipeline)


def test_valid_churn_pipeline(
    pipeline: Pipeline,
) -> None:
    """Accept the classifier feature contract."""

    registry.validate_churn_pipeline(pipeline)


def test_invalid_churn_classes(
    pipeline: Pipeline,
) -> None:
    """Reject incompatible classifier classes."""

    pipeline.named_steps["model"].classes_ = np.asarray(
        [1, 2]
    )

    with pytest.raises(ValueError):
        registry.validate_churn_pipeline(pipeline)


def test_invalid_churn_feature_names(
    pipeline: Pipeline,
) -> None:
    """Reject mismatched LightGBM feature names."""

    pipeline.named_steps[
        "model"
    ].booster_.feature_name.return_value = [
        "incorrect",
        "country__United_Kingdom",
    ]

    with pytest.raises(ValueError):
        registry.validate_churn_pipeline(pipeline)


def test_invalid_clv_estimator(
    pipeline: Pipeline,
) -> None:
    """Reject an incompatible regression estimator."""

    with pytest.raises(TypeError):
        registry.validate_clv_pipeline(
            pipeline,
            "ExtraTreesRegressor",
        )


def test_build_model_metadata(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Convert selected experiments to API metadata."""

    metadata = registry.build_model_metadata(
        churn_document,
        clv_document,
    )

    assert metadata.feature_count == 21
    assert tuple(metadata.feature_names) == MODEL_FEATURE_COLUMNS
    assert metadata.churn_model.threshold == 0.5
    assert metadata.clv_model.algorithm == "ExtraTreesRegressor"
    assert metadata.independent_test_evaluated is False
    assert metadata.churn_model.cv_target_met is False
    assert metadata.clv_model.cv_target_met is False
    assert len(metadata.limitations) == 2


def test_invalid_churn_model(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Reject unsupported selected classifiers."""

    churn_document["selected_classifier"][
        "model_name"
    ] = "random_forest"

    with pytest.raises(ValueError):
        registry.build_model_metadata(
            churn_document,
            clv_document,
        )


def test_invalid_clv_model(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Reject unsupported selected regression models."""

    clv_document["selected_regressor"][
        "model_name"
    ] = "unknown"

    with pytest.raises(ValueError):
        registry.build_model_metadata(
            churn_document,
            clv_document,
        )


def test_cross_model_count_mismatch(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Reject inconsistent model validation populations."""

    clv_document["validation_customers"] = 500

    clv_document["selected_regressor"][
        "validation_customers"
    ] = 500

    with pytest.raises(ValueError):
        registry.build_model_metadata(
            churn_document,
            clv_document,
        )


def test_cross_model_seed_mismatch(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Reject inconsistent model random seeds."""

    clv_document["selected_regressor"][
        "random_seed"
    ] = 99

    with pytest.raises(ValueError):
        registry.build_model_metadata(
            churn_document,
            clv_document,
        )


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("metrics", "r2"),
        ("cross_validation", "r2_mean"),
    ],
)
def test_invalid_r2(
    churn_document: dict,
    clv_document: dict,
    section: str,
    key: str,
) -> None:
    """Reject R-squared values above one."""

    clv_document["selected_regressor"][section][key] = 1.01

    with pytest.raises(ValueError):
        registry.build_model_metadata(
            churn_document,
            clv_document,
        )


def test_negative_r2(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Preserve mathematically valid negative R-squared."""

    clv_document["selected_regressor"]["metrics"]["r2"] = -0.5

    metadata = registry.build_model_metadata(
        churn_document,
        clv_document,
    )

    assert metadata.clv_model.metrics.r2 == -0.5


def test_clv_cv_target_met(
    churn_document: dict,
    clv_document: dict,
) -> None:
    """Avoid adding an unnecessary CV limitation."""

    clv_document["selected_regressor"][
        "cross_validation"
    ]["target_met"] = True

    metadata = registry.build_model_metadata(
        churn_document,
        clv_document,
    )

    assert len(metadata.limitations) == 1


def test_registry_metadata_copy(
    churn_document: dict,
    clv_document: dict,
    pipeline: Pipeline,
) -> None:
    """Ensure returned metadata is a defensive copy."""

    metadata = registry.build_model_metadata(
        churn_document,
        clv_document,
    )

    models = registry.ModelRegistry(
        churn_pipeline=pipeline,
        clv_pipeline=pipeline,
        metadata=metadata,
    )

    copied = models.get_metadata()

    copied.limitations.append("External modification")
    copied.churn_model.threshold = 0.7

    assert models.churn_threshold == 0.5

    assert (
        "External modification"
        not in models.get_metadata().limitations
    )


def test_load_registry(
    artifact_root: Path,
    churn_document: dict,
    pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load both selected models using existing loaders."""

    churn_loader = MagicMock(
        return_value=(
            pipeline,
            churn_document["selected_classifier"],
        )
    )

    clv_loader = MagicMock(return_value=pipeline)

    monkeypatch.setattr(
        registry,
        "load_selected_model",
        churn_loader,
    )

    monkeypatch.setattr(
        registry,
        "load_saved_model",
        clv_loader,
    )

    monkeypatch.setattr(
        registry,
        "validate_churn_pipeline",
        MagicMock(),
    )

    monkeypatch.setattr(
        registry,
        "validate_clv_pipeline",
        MagicMock(),
    )

    models = registry.load_model_registry(artifact_root)

    assert models.churn_pipeline is pipeline
    assert models.clv_pipeline is pipeline
    assert models.churn_threshold == 0.5

    churn_loader.assert_called_once_with(
        artifact_root.resolve()
    )

    clv_loader.assert_called_once_with(
        artifact_root.resolve(),
        "clv_regression_clv123.joblib",
    )


def test_changed_churn_selection(
    artifact_root: Path,
    churn_document: dict,
    pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject changes in selected classifier metadata."""

    changed = deepcopy(
        churn_document["selected_classifier"]
    )

    changed["threshold"] = 0.7

    monkeypatch.setattr(
        registry,
        "load_selected_model",
        MagicMock(return_value=(pipeline, changed)),
    )

    with pytest.raises(
        ValueError,
        match="Churn selection metadata changed",
    ):
        registry.load_model_registry(artifact_root)


def test_model_loading_failure(
    artifact_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate model loading failures."""

    monkeypatch.setattr(
        registry,
        "load_selected_model",
        MagicMock(
            side_effect=RuntimeError("Model loading failed")
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Model loading failed",
    ):
        registry.load_model_registry(artifact_root)



def test_artifact_directory_escape(
    artifact_root: Path, churn_document: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a resolved artifact outside the trusted directory."""
    selected = churn_document["selected_classifier"]
    original = Path.resolve
    artifact = artifact_root / selected["artifact_path"]

    def resolve(path: Path, *args: object, **kwargs: object) -> Path:
        if path == artifact:
            return original(artifact_root).parent / artifact.name
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(ValueError, match="Artifact escapes model directory"):
        registry.resolve_model_artifact(artifact_root, selected)


def test_classifier_probabilities_unavailable(
    pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a pipeline without callable probability inference."""
    monkeypatch.setattr(Pipeline, "predict_proba", None)
    with pytest.raises(TypeError, match="Classifier probabilities unavailable"):
        registry.validate_churn_pipeline(pipeline)


@pytest.mark.parametrize("algorithm,names,message", [
    ("WrongAlgorithm", None, "CLV estimator identity mismatch"),
    ("ExtraTreesRegressor", ["wrong", "wrong2"], "CLV transformed feature mismatch"),
])
def test_clv_contract_mismatch(
    pipeline: Pipeline, algorithm: str, names: list[str] | None, message: str,
) -> None:
    """Reject incorrect estimator identity or transformed feature names."""
    estimator = ExtraTreesRegressor()
    estimator.n_features_in_ = 2
    if names is not None:
        estimator.feature_names_in_ = np.asarray(names)
    pipeline.steps[-1] = ("model", estimator)
    with pytest.raises(ValueError, match=message):
        registry.validate_clv_pipeline(pipeline, algorithm)


def test_default_artifact_root(
    artifact_root: Path, churn_document: dict, pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve the default artifact directory using configuration."""
    config = MagicMock(return_value={"paths": {"model_artifacts": "models_artifacts"}})
    path = MagicMock(return_value=artifact_root)
    monkeypatch.setattr(registry, "load_config", config)
    monkeypatch.setattr(registry, "get_project_path", path)
    monkeypatch.setattr(registry, "load_selected_model", MagicMock(
        return_value=(pipeline, churn_document["selected_classifier"]),
    ))
    monkeypatch.setattr(registry, "load_saved_model", MagicMock(return_value=pipeline))
    monkeypatch.setattr(registry, "validate_churn_pipeline", MagicMock())
    monkeypatch.setattr(registry, "validate_clv_pipeline", MagicMock())
    assert registry.load_model_registry().churn_threshold == 0.5
    config.assert_called_once_with()
    path.assert_called_once_with("models_artifacts")


def test_registry_metadata_snapshot(
    churn_document: dict, clv_document: dict, pipeline: Pipeline,
) -> None:
    """Protect the registry from constructor and property aliasing."""
    metadata = registry.build_model_metadata(churn_document, clv_document)
    models = registry.ModelRegistry(pipeline, pipeline, metadata)
    metadata.churn_model.threshold = 0.8
    metadata.limitations.clear()
    exposed = models.metadata
    exposed.churn_model.threshold = 0.9
    exposed.feature_names.clear()
    assert models.churn_threshold == 0.5
    assert models.metadata.limitations
    assert tuple(models.metadata.feature_names) == MODEL_FEATURE_COLUMNS
