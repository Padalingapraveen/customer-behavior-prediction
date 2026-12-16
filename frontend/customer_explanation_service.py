"""Read-only individual SHAP explanations for stored customer predictions."""

import hashlib
import json
import logging

import numpy as np
import pandas as pd

from api.schemas.prediction import MODEL_FEATURE_COLUMNS
from frontend.customer_service import CustomerSearchResult
from src.data.interim_loader import load_interim_dataset
from src.explainability.shap_dataset import (
    ShapPreparedData,
    load_selected_model,
    validate_feature_names,
    validate_predictions,
)
from src.explainability.shap_engine import (
    ShapExplanationResult,
    calculate_shap_explanations,
)
from src.explainability.shap_local import (
    LOCAL_COLUMNS,
    build_customer_records,
    validate_local_table,
)
from src.models.dataset import load_model_dataset
from src.models.preprocessing import attach_customer_country, get_model_inputs
from src.utils.config import get_project_path, load_config

logger = logging.getLogger(__name__)


def load_explanation_dataset() -> pd.DataFrame:
    """Restore the historical customer features and country information."""
    dataset = load_model_dataset()
    transactions = load_interim_dataset("customer_transactions")
    dataset = attach_customer_country(dataset, transactions)
    if dataset.empty or not dataset["customer_id"].is_unique:
        raise ValueError("Invalid historical customer feature inventory")
    return dataset


def prepare_individual_shap_data(
    customer: CustomerSearchResult,
    dataset: pd.DataFrame,
) -> ShapPreparedData:
    """Align a single historical feature row with its stored prediction."""
    if customer.status != "scored" or customer.profile is None:
        raise ValueError("A scored customer is required")
    profile = customer.profile
    config = load_config()
    settings = config["explainability"]["shap"]
    features = config["features"]
    if (
        str(profile["prediction_date"]) != str(features["prediction_date"])
        or profile["prediction_horizon_days"] != features["churn_window_days"]
        or profile["customer_id"] != customer.customer_id
    ):
        raise ValueError("Stored prediction does not match historical snapshot")

    row = dataset.loc[dataset["customer_id"].eq(customer.customer_id)].copy()
    if len(row) != 1:
        raise ValueError("Expected exactly one historical customer feature row")
    if (
        str(pd.Timestamp(row["prediction_date"].iloc[0]).date())
        != str(profile["prediction_date"])
        or row["country"].iloc[0] != profile["country"]
    ):
        raise ValueError("Historical customer identity or date mismatch")

    root = get_project_path(config["paths"]["model_artifacts"])
    pipeline, selected = load_selected_model(root)
    if (
        selected["model_name"] != profile["churn_model_name"]
        or selected["experiment_id"] != profile["churn_experiment_id"]
        or float(selected["threshold"]) != float(profile["churn_threshold"])
    ):
        raise ValueError("Stored churn model provenance mismatch")
    threshold = float(selected["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid churn threshold")

    output = settings["output"]
    metadata_path = root / output["directory"] / output["metadata"]
    model = json.loads(metadata_path.read_text(encoding="utf-8"))["model"]
    model_path = root / selected["artifact_path"]
    fingerprint = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if (
        model["artifact_path"] != selected["artifact_path"]
        or model["experiment_id"] != selected["experiment_id"]
        or model["model_name"] != selected["model_name"]
        or model["artifact_sha256"].lower() != fingerprint
    ):
        raise ValueError("Fitted churn artifact fingerprint mismatch")

    original, _ = get_model_inputs(row)
    if set(original.columns) != set(MODEL_FEATURE_COLUMNS):
        raise ValueError("Historical predictor schema mismatch")
    original = original.loc[:, list(MODEL_FEATURE_COLUMNS)].copy()
    preprocessor = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["model"]
    transformed = preprocessor.transform(original)
    names = [str(name) for name in preprocessor.named_steps[
        "columns"
    ].get_feature_names_out()]
    model_names = classifier.booster_.feature_name()
    validate_feature_names(names, model_names)
    if (
        not isinstance(transformed, pd.DataFrame)
        or not transformed.index.equals(original.index)
        or transformed.columns.tolist() != names
        or transformed.shape != (1, classifier.n_features_in_)
        or not np.isfinite(transformed.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Invalid transformed customer feature row")

    probabilities = np.asarray(pipeline.predict_proba(original)[:, 1], dtype=float)
    classifier_probabilities = np.asarray(
        classifier.predict_proba(transformed)[:, 1], dtype=float
    )
    raw_scores = np.asarray(
        classifier.booster_.predict(transformed, raw_score=True), dtype=float
    )
    validate_predictions(
        probabilities, classifier_probabilities, raw_scores,
        atol=settings["additivity_atol"], rtol=settings["additivity_rtol"],
    )
    predictions = (probabilities >= threshold).astype(np.int64)
    stored = float(profile["churn_probability"])
    if (
        probabilities.shape != (1,)
        or not 0 <= stored <= 1
        or not np.isclose(probabilities[0], stored, atol=1e-10, rtol=0)
        or int(predictions[0]) != profile["churn_class"]
    ):
        raise ValueError("Stored churn prediction could not be reproduced")

    return ShapPreparedData(
        pipeline=pipeline, classifier=classifier, selection=selected.copy(),
        customer_ids=(customer.customer_id,), original_features=original,
        transformed_features=transformed.copy(), feature_names=tuple(names),
        model_feature_names=tuple(model_names), probabilities=probabilities,
        raw_scores=raw_scores, predictions=predictions, threshold=threshold,
    )


def explain_customer_shap(
    customer: CustomerSearchResult,
    dataset: pd.DataFrame,
) -> tuple[ShapExplanationResult, pd.DataFrame]:
    """Calculate verified log-odds contributions for a single customer."""
    prepared = prepare_individual_shap_data(customer, dataset)
    result = calculate_shap_explanations(prepared)
    table = pd.DataFrame(build_customer_records(result, 0), columns=LOCAL_COLUMNS)
    for column in ("customer_id", "feature_index", "contribution_rank"):
        table[column] = table[column].astype(np.int64)
    validate_local_table(table, result, prepared.customer_ids)
    logger.info("Individual SHAP verified | customer_id=%d", customer.customer_id)
    return result, table
