"""Prepare fitted LightGBM models and validation data for SHAP."""

import json
import logging

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data.interim_loader import load_interim_dataset
from src.models.dataset import load_model_dataset
from src.models.preprocessing import (
    attach_customer_country,
    get_model_inputs,
)
from src.models.splitter import split_dataset
from src.models.ensemble_pipeline import verify_split_manifest
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.utils.config import load_config, get_project_path


logger = logging.getLogger(__name__)


@dataclass
class ShapPreparedData:
    """Hold aligned model inputs and predictions for explanation."""

    pipeline: Pipeline
    classifier: LGBMClassifier
    selection: dict[str, Any]
    customer_ids: tuple[int, ...]
    original_features: pd.DataFrame
    transformed_features: pd.DataFrame
    feature_names: tuple[str, ...]
    model_feature_names: tuple[str, ...]
    probabilities: np.ndarray
    raw_scores: np.ndarray
    predictions: np.ndarray
    threshold: float


def validate_feature_names(
    feature_names: list[str],
    model_feature_names: list[str],
) -> None:
    """Verify feature identity after LightGBM name normalization."""

    if not feature_names:
        raise ValueError("Feature names cannot be empty")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in feature_names + model_feature_names
    ):
        raise ValueError("Invalid feature name")

    if len(feature_names) != len(model_feature_names):
        raise ValueError("Feature name count mismatch")

    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate preprocessing feature names")

    normalized = [
        name.replace(" ", "_")
        for name in feature_names
    ]

    if len(set(normalized)) != len(normalized):
        raise ValueError("Normalized feature name collision")

    if normalized != model_feature_names:
        raise ValueError("Model feature names or ordering mismatch")


def load_selected_model(
    artifact_root: Path,
) -> tuple[Pipeline, dict[str, Any]]:
    """Restore the provisional selected LightGBM pipeline."""

    artifact_root = artifact_root.resolve()

    selection_path = (
        artifact_root
        / "ann"
        / "churn_model_selection.json"
    )

    if not selection_path.is_file():
        raise FileNotFoundError(selection_path)

    metadata = json.loads(
        selection_path.read_text(encoding="utf-8")
    )

    if not isinstance(metadata, dict):
        raise ValueError("Invalid selection metadata")

    selected = metadata.get("selected_classifier")

    if not isinstance(selected, dict):
        raise ValueError("Missing selected classifier")

    if selected.get("model_name") != "lightgbm":
        raise ValueError("Selected model must be LightGBM")

    if selected.get("selection_status") != "provisional":
        raise ValueError("Unexpected model selection status")

    filename = selected.get("artifact_path")

    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or Path(filename).suffix != ".joblib"
    ):
        raise ValueError("Invalid model artifact filename")

    model_path = (artifact_root / filename).resolve()

    if model_path.parent != artifact_root:
        raise ValueError("Model artifact escapes artifact directory")

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    protected = calculate_file_hashes(
        [selection_path, model_path]
    )

    try:
        pipeline = joblib.load(model_path)

        if not isinstance(pipeline, Pipeline):
            raise TypeError("Expected fitted sklearn Pipeline")

        if list(pipeline.named_steps) != [
            "preprocessing",
            "model",
        ]:
            raise ValueError("Unexpected pipeline structure")

        classifier = pipeline.named_steps["model"]

        if not isinstance(classifier, LGBMClassifier):
            raise TypeError("Expected LightGBM classifier")

        check_is_fitted(classifier)

        if not np.array_equal(
            classifier.classes_,
            np.array([0, 1]),
        ):
            raise ValueError("Unexpected classifier classes")

        return pipeline, selected

    finally:
        verify_file_integrity(protected)


def validate_predictions(
    probabilities: np.ndarray,
    classifier_probabilities: np.ndarray,
    raw_scores: np.ndarray,
    atol: float,
    rtol: float,
) -> None:
    """Verify prediction consistency and sigmoid reconstruction."""

    arrays = (
        probabilities,
        classifier_probabilities,
        raw_scores,
    )

    if not all(
        isinstance(array, np.ndarray)
        and array.ndim == 1
        and array.size > 0
        and np.isfinite(array).all()
        for array in arrays
    ):
        raise ValueError("Invalid prediction arrays")

    if len({array.shape for array in arrays}) != 1:
        raise ValueError("Prediction shape mismatch")

    for values in (
        probabilities,
        classifier_probabilities,
    ):
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Probability outside valid range")

    if not np.allclose(
        probabilities,
        classifier_probabilities,
        atol=atol,
        rtol=rtol,
    ):
        raise ValueError("Classifier probability mismatch")

    if not np.allclose(
        probabilities,
        expit(raw_scores),
        atol=atol,
        rtol=rtol,
    ):
        raise ValueError("Raw score reconstruction mismatch")


def prepare_shap_data(
    pipeline: Pipeline,
    selected: dict[str, Any],
    validation: pd.DataFrame,
) -> ShapPreparedData:
    """Prepare validation features without fitting the model."""

    settings = load_config()["explainability"]["shap"]

    if settings["evaluation_partition"] != "validation":
        raise ValueError("Only validation explanations are supported")

    if settings["positive_class"] != 1:
        raise ValueError("Positive class must represent churn")

    if validation.empty:
        raise ValueError("Validation dataset cannot be empty")

    if len(validation) != selected["validation_customers"]:
        raise ValueError("Validation customer count mismatch")

    ids = validation["customer_id"]

    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Invalid or duplicate customer IDs")

    if (
        not pd.api.types.is_integer_dtype(ids)
        or (ids <= 0).any()
    ):
        raise ValueError("Customer IDs must be positive integers")

    customer_ids = tuple(int(value) for value in ids)

    threshold = selected["threshold"]

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("Invalid classification threshold")

    X_validation, y_validation = get_model_inputs(validation)

    if (
        not X_validation.index.equals(validation.index)
        or not y_validation.index.equals(validation.index)
    ):
        raise ValueError("Validation row alignment mismatch")

    preprocessor = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["model"]

    transformed = preprocessor.transform(X_validation)

    if not isinstance(transformed, pd.DataFrame):
        raise TypeError("Expected transformed feature DataFrame")

    if not transformed.index.equals(X_validation.index):
        raise ValueError("Transformed row alignment mismatch")

    feature_names = [
        str(name)
        for name in preprocessor.named_steps[
            "columns"
        ].get_feature_names_out()
    ]

    model_feature_names = classifier.booster_.feature_name()

    validate_feature_names(
        feature_names,
        model_feature_names,
    )

    if transformed.columns.tolist() != feature_names:
        raise ValueError("Transformed feature ordering mismatch")

    values = transformed.to_numpy(dtype=np.float64)

    if values.shape != (
        len(validation),
        classifier.n_features_in_,
    ):
        raise ValueError("Transformed feature shape mismatch")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite transformed features")

    probabilities = np.asarray(
        pipeline.predict_proba(X_validation)[:, 1],
        dtype=np.float64,
    )

    classifier_probabilities = np.asarray(
        classifier.predict_proba(transformed)[:, 1],
        dtype=np.float64,
    )

    raw_scores = np.asarray(
        classifier.booster_.predict(
            transformed,
            raw_score=True,
        ),
        dtype=np.float64,
    )

    validate_predictions(
        probabilities,
        classifier_probabilities,
        raw_scores,
        atol=settings["additivity_atol"],
        rtol=settings["additivity_rtol"],
    )

    if probabilities.shape != (len(validation),):
        raise ValueError("Customer prediction count mismatch")

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    logger.info(
        "SHAP dataset prepared: %d customers, %d features",
        len(validation),
        len(feature_names),
    )

    return ShapPreparedData(
        pipeline=pipeline,
        classifier=classifier,
        selection=selected.copy(),
        customer_ids=customer_ids,
        original_features=X_validation.copy(),
        transformed_features=transformed.copy(),
        feature_names=tuple(feature_names),
        model_feature_names=tuple(model_feature_names),
        probabilities=probabilities,
        raw_scores=raw_scores,
        predictions=predictions,
        threshold=float(threshold),
    )


def load_shap_prepared_data() -> ShapPreparedData:
    """Load the selected model and verified validation partition."""

    config = load_config()

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    )

    processed_root = get_project_path(
        config["paths"]["processed_data"]
    )

    manifest_path = (
        processed_root
        / config["modeling"]["output"]["split_manifest"]
    )

    protected = calculate_file_hashes([manifest_path])

    try:
        pipeline, selected = load_selected_model(
            artifact_root
        )

        dataset = load_model_dataset()

        transactions = load_interim_dataset(
            "customer_transactions"
        )

        dataset = attach_customer_country(
            dataset,
            transactions,
        )

        splits = split_dataset(dataset)

        verify_split_manifest(splits)

        return prepare_shap_data(
            pipeline,
            selected,
            splits["validation"].copy(),
        )

    finally:
        verify_file_integrity(protected)