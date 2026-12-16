"""Read-only individual LIME explanations using the fitted churn model."""

import logging

import numpy as np
import pandas as pd

from frontend.customer_explanation_service import prepare_individual_shap_data
from frontend.customer_service import CustomerSearchResult
from src.explainability.lime_comparison import (
    CustomerExplanationComparison,
    compare_customer_explanations,
)
from src.explainability.lime_dataset import (
    LimePreparedData,
    build_lime_schema,
    encode_compact_features,
    verify_feature_roundtrip,
)
from src.explainability.lime_engine import (
    LimeCustomerExplanation,
    explain_lime_customer,
    get_lime_settings,
)
from src.explainability.shap_engine import calculate_shap_explanations
from src.models.ensemble_pipeline import verify_split_manifest
from src.models.preprocessing import get_model_inputs
from src.models.splitter import split_dataset

logger = logging.getLogger(__name__)


def prepare_individual_lime_data(
    customer: CustomerSearchResult,
    dataset: pd.DataFrame,
) -> LimePreparedData:
    """Restore the training reference and align one stored prediction.

    Operational explanations may target training customers. The original
    evaluation pipeline retains its strict train/validation separation.
    """
    shap_data = prepare_individual_shap_data(customer, dataset)
    splits = split_dataset(dataset.copy(deep=True))
    verify_split_manifest(splits)
    train = splits["train"].copy()
    training_ids = tuple(int(value) for value in train["customer_id"])
    if len(training_ids) < 2 or len(set(training_ids)) != len(training_ids):
        raise ValueError("Invalid LIME training customer inventory")
    original, _ = get_model_inputs(train)
    if not original.index.equals(train.index):
        raise ValueError("Training customer index mismatch")
    if set(original.columns) != set(shap_data.original_features.columns):
        raise ValueError("Training predictor schema mismatch")
    original = original.loc[:, shap_data.original_features.columns].copy()
    transformed = shap_data.pipeline.named_steps["preprocessing"].transform(original)
    if not isinstance(transformed, pd.DataFrame):
        raise TypeError("Expected transformed training DataFrame")
    if not transformed.index.equals(original.index):
        raise ValueError("Training feature index mismatch")
    if not np.array_equal(shap_data.classifier.classes_, [0, 1]):
        raise ValueError("Unexpected classifier classes")
    schema = build_lime_schema(shap_data.feature_names)
    reference = encode_compact_features(transformed, schema)
    instance = encode_compact_features(shap_data.transformed_features, schema)
    verify_feature_roundtrip(transformed, reference, schema)
    verify_feature_roundtrip(shap_data.transformed_features, instance, schema)
    prepared = LimePreparedData(
        shap_data=shap_data,
        schema=schema,
        training_customer_ids=training_ids,
        training_reference=reference,
        validation_features=instance,
    )
    if not np.allclose(
        prepared.predict_proba(instance)[:, 1],
        shap_data.probabilities,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("Compact prediction mismatch")
    return prepared


def explain_customer_lime(
    customer: CustomerSearchResult,
    dataset: pd.DataFrame,
) -> tuple[LimeCustomerExplanation, CustomerExplanationComparison]:
    """Generate an individual LIME explanation and aligned SHAP comparison.

    Risk labels refer to the stored classification threshold, not extrema
    or membership in the historical representative-customer set.
    """
    prepared = prepare_individual_lime_data(customer, dataset)
    settings = get_lime_settings(len(prepared.schema.compact_feature_names))
    risk_type = "high_risk" if prepared.shap_data.predictions[0] else "low_risk"
    lime_result = explain_lime_customer(
        prepared, customer.customer_id, risk_type, settings,
    )
    shap_result = calculate_shap_explanations(prepared.shap_data)
    comparison = compare_customer_explanations(
        shap_result, lime_result, prepared.schema, settings.num_features,
    )
    logger.info("Individual LIME verified | customer_id=%d", customer.customer_id)
    return lime_result, comparison
