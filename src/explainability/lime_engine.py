"""Generate deterministic local LIME explanations for churn predictions."""

import logging
from dataclasses import dataclass

import numpy as np
from lime.lime_tabular import LimeTabularExplainer

from src.explainability.lime_dataset import LimePreparedData
from src.utils.config import load_config


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LimeSettings:
    """Store validated LIME explanation settings."""

    random_seed: int
    positive_class: int
    num_samples: int
    num_features: int
    discretize_continuous: bool
    discretizer: str
    sample_around_instance: bool


@dataclass(frozen=True)
class LimeFeatureContribution:
    """Represent one local surrogate feature contribution."""

    rank: int
    feature_index: int
    feature_name: str
    feature_value: float
    rule: str
    weight: float
    direction: str


@dataclass(frozen=True)
class LimeCustomerExplanation:
    """Store a complete customer-level LIME explanation."""

    customer_id: int
    risk_type: str
    row_index: int
    churn_probability: float
    predicted_class: int
    threshold: float
    local_prediction: float
    local_predicted_class: int
    classification_agreement: bool
    intercept: float
    fidelity_r2: float
    approximation_error: float
    reconstruction_error: float
    num_samples: int
    contributions: tuple[LimeFeatureContribution, ...]


def validate_lime_settings(
    settings: LimeSettings,
    feature_count: int,
) -> None:
    """Validate LIME settings before generating explanations."""

    if type(settings.random_seed) is not int:
        raise ValueError("Random seed must be an integer")

    if not 0 <= settings.random_seed < 2**32:
        raise ValueError("Random seed outside valid range")

    if type(settings.positive_class) is not int:
        raise ValueError("Positive class must be an integer")

    if settings.positive_class != 1:
        raise ValueError("Unsupported positive class")

    if type(settings.num_samples) is not int:
        raise ValueError("Sample count must be an integer")

    if settings.num_samples < 2:
        raise ValueError("At least two samples are required")

    if type(settings.num_features) is not int:
        raise ValueError("Feature count must be an integer")

    if not 1 <= settings.num_features <= feature_count:
        raise ValueError("Invalid explanation feature count")

    if type(settings.discretize_continuous) is not bool:
        raise ValueError("Invalid discretization setting")

    if not settings.discretize_continuous:
        raise ValueError(
            "Continuous discretization is required"
        )

    if settings.discretizer != "quartile":
        raise ValueError("Unsupported discretizer")

    if type(settings.sample_around_instance) is not bool:
        raise ValueError("Invalid sampling setting")


def get_lime_settings(
    feature_count: int,
) -> LimeSettings:
    """Load and validate configured LIME settings."""

    config = load_config()

    options = config["explainability"]["lime"]

    if options["reference_partition"] != "train":
        raise ValueError("LIME reference must use training data")

    if options["evaluation_partition"] != "validation":
        raise ValueError(
            "LIME evaluation must use validation data"
        )

    settings = LimeSettings(
        random_seed=config["project"]["random_seed"],
        positive_class=options["positive_class"],
        num_samples=options["num_samples"],
        num_features=options["num_features"],
        discretize_continuous=options[
            "discretize_continuous"
        ],
        discretizer=options["discretizer"],
        sample_around_instance=options[
            "sample_around_instance"
        ],
    )

    validate_lime_settings(
        settings,
        feature_count,
    )

    return settings


def create_lime_explainer(
    data: LimePreparedData,
    settings: LimeSettings,
) -> LimeTabularExplainer:
    """Create a fresh deterministic training-reference explainer."""

    schema = data.schema

    validate_lime_settings(
        settings,
        len(schema.compact_feature_names),
    )

    reference = data.training_reference

    if reference.ndim != 2:
        raise ValueError("Invalid training reference dimensions")

    if reference.shape[0] < 2:
        raise ValueError("Insufficient training reference rows")

    if reference.shape[1] != len(
        schema.compact_feature_names
    ):
        raise ValueError("Training reference feature mismatch")

    if not np.isfinite(reference).all():
        raise ValueError("Non-finite training reference")

    return LimeTabularExplainer(
        training_data=reference.copy(),
        feature_names=list(
            schema.compact_feature_names
        ),
        class_names=["Retained", "Churn"],
        categorical_features=[
            schema.country_index
        ],
        categorical_names={
            schema.country_index: list(
                schema.country_names
            )
        },
        mode="classification",
        discretize_continuous=(
            settings.discretize_continuous
        ),
        discretizer=settings.discretizer,
        sample_around_instance=(
            settings.sample_around_instance
        ),
        random_state=settings.random_seed,
    )


def get_contribution_direction(
    weight: float,
) -> str:
    """Return the direction of a local surrogate weight."""

    if not np.isfinite(weight):
        raise ValueError("Non-finite contribution weight")

    if weight > 0:
        return "increases_churn_score"

    if weight < 0:
        return "decreases_churn_score"

    return "neutral"


def build_feature_contributions(
    data: LimePreparedData,
    instance: np.ndarray,
    feature_weights: list[tuple[int, float]],
    rules: list[tuple[str, float]],
    max_features: int,
) -> tuple[LimeFeatureContribution, ...]:
    """Build validated and ranked local feature contributions."""

    names = data.schema.compact_feature_names

    if not feature_weights:
        raise ValueError("Empty LIME feature contributions")

    if len(feature_weights) > max_features:
        raise ValueError("Too many LIME contributions")

    if len(feature_weights) != len(rules):
        raise ValueError("Feature and rule count mismatch")

    contributions = []

    seen = set()

    previous_magnitude = float("inf")

    for rank, (
        (index, weight),
        (rule, rule_weight),
    ) in enumerate(
        zip(feature_weights, rules),
        start=1,
    ):
        if not isinstance(index, (int, np.integer)):
            raise ValueError("Invalid feature index type")

        index = int(index)

        if not 0 <= index < len(names):
            raise ValueError("Feature index outside valid range")

        if index in seen:
            raise ValueError("Duplicate explanation feature")

        seen.add(index)

        weight = float(weight)
        rule_weight = float(rule_weight)

        if not np.isfinite(weight):
            raise ValueError("Non-finite explanation weight")

        if not np.isfinite(rule_weight):
            raise ValueError("Non-finite rule weight")

        if not np.isclose(
            weight,
            rule_weight,
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Feature and rule weight mismatch")

        if not isinstance(rule, str) or not rule.strip():
            raise ValueError("Invalid explanation rule")

        magnitude = abs(weight)

        if magnitude > previous_magnitude + 1e-12:
            raise ValueError("Incorrect contribution ranking")

        previous_magnitude = magnitude

        feature_value = float(instance[index])

        if not np.isfinite(feature_value):
            raise ValueError("Non-finite feature value")

        contributions.append(
            LimeFeatureContribution(
                rank=rank,
                feature_index=index,
                feature_name=names[index],
                feature_value=feature_value,
                rule=rule,
                weight=weight,
                direction=get_contribution_direction(
                    weight
                ),
            )
        )

    return tuple(contributions)


def explain_lime_customer(
    data: LimePreparedData,
    customer_id: int,
    risk_type: str,
    settings: LimeSettings | None = None,
) -> LimeCustomerExplanation:
    """Explain one validation customer without modifying the model."""

    if risk_type not in {
        "low_risk",
        "high_risk",
        "borderline",
    }:
        raise ValueError("Unsupported customer risk type")

    if customer_id not in data.shap_data.customer_ids:
        raise ValueError("Customer not found in validation data")

    feature_count = len(
        data.schema.compact_feature_names
    )

    if settings is None:
        settings = get_lime_settings(
            feature_count
        )

    validate_lime_settings(
        settings,
        feature_count,
    )

    row_index = data.shap_data.customer_ids.index(
        customer_id
    )

    instance = data.validation_features[
        row_index
    ].copy()

    if instance.shape != (feature_count,):
        raise ValueError("Invalid customer feature dimensions")

    if not np.isfinite(instance).all():
        raise ValueError("Non-finite customer features")

    threshold = float(
        data.shap_data.threshold
    )

    if not np.isfinite(threshold):
        raise ValueError("Non-finite classification threshold")

    if not 0 < threshold < 1:
        raise ValueError("Invalid classification threshold")

    positive_class = settings.positive_class

    probability = float(
        data.predict_proba(
            instance.reshape(1, -1)
        )[0, positive_class]
    )

    expected_probability = float(
        data.shap_data.probabilities[
            row_index
        ]
    )

    if not np.isclose(
        probability,
        expected_probability,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("Original probability mismatch")

    explainer = create_lime_explainer(
        data,
        settings,
    )

    evaluated_samples = 0

    def predict_checked(
        samples: np.ndarray,
    ) -> np.ndarray:
        """Count validated perturbations and predict probabilities."""

        nonlocal evaluated_samples

        probabilities = data.predict_proba(
            samples
        )

        evaluated_samples += len(samples)

        return probabilities

    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=predict_checked,
        labels=(positive_class,),
        num_features=settings.num_features,
        num_samples=settings.num_samples,
    )

    if evaluated_samples != settings.num_samples:
        raise ValueError("Unexpected perturbation sample count")

    feature_weights = explanation.as_map()[
        positive_class
    ]

    rules = explanation.as_list(
        label=positive_class
    )

    contributions = build_feature_contributions(
        data=data,
        instance=instance,
        feature_weights=feature_weights,
        rules=rules,
        max_features=settings.num_features,
    )

    intercept = float(
        explanation.intercept[
            positive_class
        ]
    )

    local_values = np.asarray(
        explanation.local_pred,
        dtype=np.float64,
    ).reshape(-1)

    if local_values.size != 1:
        raise ValueError("Unexpected local prediction dimensions")

    local_prediction = float(
        local_values[0]
    )

    fidelity = float(
        explanation.score
    )

    if not np.isfinite(
        [intercept, local_prediction, fidelity]
    ).all():
        raise ValueError("Non-finite local explanation metrics")

    if fidelity > 1.0 + 1e-12:
        raise ValueError("Invalid local fidelity score")

    explained_probability = float(
        explanation.predict_proba[
            positive_class
        ]
    )

    if not np.isclose(
        explained_probability,
        probability,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("LIME explained probability mismatch")

    reconstructed_prediction = (
        intercept
        + sum(
            item.weight
            for item in contributions
        )
    )

    reconstruction_error = abs(
        reconstructed_prediction
        - local_prediction
    )

    if reconstruction_error > 1e-10:
        raise ValueError("Local prediction reconstruction failed")

    approximation_error = abs(
        probability - local_prediction
    )

    predicted_class = int(
        probability >= threshold
    )

    local_predicted_class = int(
        local_prediction >= threshold
    )

    agreement = (
        predicted_class
        == local_predicted_class
    )

    if not agreement:
        logger.warning(
            "LIME classification disagreement: "
            "customer=%s model=%.6f surrogate=%.6f",
            customer_id,
            probability,
            local_prediction,
        )

    if not 0 <= local_prediction <= 1:
        logger.warning(
            "LIME surrogate output outside probability range: "
            "customer=%s output=%.6f",
            customer_id,
            local_prediction,
        )

    logger.info(
        "Generated LIME explanation: "
        "customer=%s fidelity=%.6f error=%.6f",
        customer_id,
        fidelity,
        approximation_error,
    )

    return LimeCustomerExplanation(
        customer_id=int(customer_id),
        risk_type=risk_type,
        row_index=row_index,
        churn_probability=probability,
        predicted_class=predicted_class,
        threshold=threshold,
        local_prediction=local_prediction,
        local_predicted_class=local_predicted_class,
        classification_agreement=agreement,
        intercept=intercept,
        fidelity_r2=fidelity,
        approximation_error=approximation_error,
        reconstruction_error=reconstruction_error,
        num_samples=evaluated_samples,
        contributions=contributions,
    )


def explain_lime_customers(
    data: LimePreparedData,
    representatives: tuple[tuple[str, int], ...],
    settings: LimeSettings | None = None,
) -> tuple[LimeCustomerExplanation, ...]:
    """Generate explanations for selected representative customers."""

    if not representatives:
        raise ValueError("No representative customers supplied")

    customer_ids = [
        customer_id
        for _, customer_id in representatives
    ]

    risk_types = [
        risk_type
        for risk_type, _ in representatives
    ]

    if len(set(customer_ids)) != len(customer_ids):
        raise ValueError("Duplicate representative customers")

    if len(set(risk_types)) != len(risk_types):
        raise ValueError("Duplicate representative risk types")

    if settings is None:
        settings = get_lime_settings(
            len(data.schema.compact_feature_names)
        )

    return tuple(
        explain_lime_customer(
            data=data,
            customer_id=customer_id,
            risk_type=risk_type,
            settings=settings,
        )
        for risk_type, customer_id in representatives
    )