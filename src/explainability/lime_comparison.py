"""Compare SHAP and LIME explanations for representative customers."""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from src.explainability.lime_dataset import LimeFeatureSchema
from src.explainability.lime_engine import LimeCustomerExplanation
from src.explainability.shap_engine import ShapExplanationResult


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureComparison:
    """Store aligned feature-level explanation comparisons."""

    feature_name: str
    shap_rank: int | None
    lime_rank: int | None
    shap_value: float | None
    lime_weight: float | None
    membership: str
    direction_agreement: bool | None


@dataclass(frozen=True)
class CustomerExplanationComparison:
    """Store comparative metrics for one representative customer."""

    customer_id: int
    risk_type: str
    churn_probability: float
    top_k: int
    shap_feature_count: int
    lime_feature_count: int
    overlap_count: int
    overlap_percentage: float
    jaccard_similarity: float
    comparable_direction_count: int
    matching_direction_count: int
    direction_agreement_percentage: float | None
    rank_correlation: float | None
    shap_dominant_feature: str
    lime_dominant_feature: str
    dominant_feature_agreement: bool
    lime_fidelity_r2: float
    lime_approximation_error: float
    lime_classification_agreement: bool
    features: tuple[FeatureComparison, ...]


def align_shap_features(
    feature_names: tuple[str, ...],
    values: np.ndarray,
    schema: LimeFeatureSchema,
) -> dict[str, float]:
    """Align SHAP contributions with the compact LIME schema."""

    if tuple(feature_names) != schema.feature_names:
        raise ValueError("SHAP feature schema mismatch")

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.shape != (len(feature_names),):
        raise ValueError("Invalid SHAP contribution dimensions")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite SHAP contributions")

    original = dict(
        zip(feature_names, values)
    )

    aligned = {
        name: float(original[name])
        for name in schema.numeric_features
    }

    aligned["country"] = float(
        sum(
            original[name]
            for name in schema.country_features
        )
    )

    if tuple(aligned) != schema.compact_feature_names:
        raise ValueError("Compact feature alignment failed")

    if not np.isfinite(
        list(aligned.values())
    ).all():
        raise ValueError("Non-finite aligned contributions")

    if not np.isclose(
        sum(aligned.values()),
        values.sum(),
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("SHAP contribution preservation failed")

    return aligned


def rank_shap_features(
    contributions: dict[str, float],
    top_k: int,
) -> dict[str, float]:
    """Rank SHAP features by absolute contribution magnitude."""

    if not contributions:
        raise ValueError("Empty SHAP contributions")

    if type(top_k) is not int:
        raise ValueError("Top-k must be an integer")

    if not 1 <= top_k <= len(contributions):
        raise ValueError("Invalid top-k feature count")

    if not np.isfinite(
        list(contributions.values())
    ).all():
        raise ValueError("Non-finite SHAP contributions")

    ranked = sorted(
        contributions.items(),
        key=lambda item: (
            -abs(item[1]),
            item[0],
        ),
    )

    return dict(ranked[:top_k])


def compare_directions(
    shap_value: float,
    lime_weight: float,
) -> bool | None:
    """Compare contribution signs without comparing magnitudes."""

    if not np.isfinite(
        [shap_value, lime_weight]
    ).all():
        raise ValueError("Non-finite contribution values")

    if shap_value == 0 or lime_weight == 0:
        return None

    return bool(
        np.sign(shap_value)
        == np.sign(lime_weight)
    )


def calculate_rank_correlation(
    shap_ranks: dict[str, int],
    lime_ranks: dict[str, int],
) -> float | None:
    """Calculate Spearman correlation among shared features."""

    common = sorted(
        set(shap_ranks) & set(lime_ranks),
        key=lambda name: shap_ranks[name],
    )

    if len(common) < 2:
        return None

    shap_values = [
        shap_ranks[name]
        for name in common
    ]

    lime_values = [
        lime_ranks[name]
        for name in common
    ]

    if len(set(shap_values)) != len(shap_values):
        raise ValueError("Duplicate SHAP ranks")

    if len(set(lime_values)) != len(lime_values):
        raise ValueError("Duplicate LIME ranks")

    correlation = float(
        spearmanr(
            shap_values,
            lime_values,
        ).statistic
    )

    if not np.isfinite(correlation):
        raise ValueError("Non-finite rank correlation")

    if not -1.0 - 1e-12 <= correlation <= 1.0 + 1e-12:
        raise ValueError("Invalid rank correlation")

    return correlation


def build_feature_comparisons(
    shap_top: dict[str, float],
    lime_top: dict[str, float],
) -> tuple[FeatureComparison, ...]:
    """Compare the union of both methods' selected features."""

    if not shap_top or not lime_top:
        raise ValueError("Empty explanation feature set")

    if not np.isfinite(
        list(shap_top.values())
        + list(lime_top.values())
    ).all():
        raise ValueError("Non-finite explanation contributions")

    shap_ranks = {
        name: rank
        for rank, name in enumerate(
            shap_top,
            start=1,
        )
    }

    lime_ranks = {
        name: rank
        for rank, name in enumerate(
            lime_top,
            start=1,
        )
    }

    ordered_names = list(shap_top)

    ordered_names.extend(
        name
        for name in lime_top
        if name not in shap_top
    )

    comparisons = []

    for name in ordered_names:

        shap_value = shap_top.get(name)

        lime_weight = lime_top.get(name)

        if name in shap_top and name in lime_top:

            membership = "shared"

            agreement = compare_directions(
                shap_top[name],
                lime_top[name],
            )

        elif name in shap_top:

            membership = "shap_only"

            agreement = None

        else:

            membership = "lime_only"

            agreement = None

        comparisons.append(
            FeatureComparison(
                feature_name=name,
                shap_rank=shap_ranks.get(name),
                lime_rank=lime_ranks.get(name),
                shap_value=shap_value,
                lime_weight=lime_weight,
                membership=membership,
                direction_agreement=agreement,
            )
        )

    return tuple(comparisons)


def compare_customer_explanations(
    shap_result: ShapExplanationResult,
    lime_result: LimeCustomerExplanation,
    schema: LimeFeatureSchema,
    top_k: int,
) -> CustomerExplanationComparison:
    """Compare SHAP and LIME for the same validation customer."""

    customer_id = lime_result.customer_id

    if customer_id not in shap_result.customer_ids:
        raise ValueError("Customer not found in SHAP results")

    row_index = shap_result.customer_ids.index(
        customer_id
    )

    if row_index != lime_result.row_index:
        raise ValueError("Customer row alignment mismatch")

    expected_shape = (
        len(shap_result.customer_ids),
        len(shap_result.feature_names),
    )

    if shap_result.values.shape != expected_shape:
        raise ValueError("Invalid SHAP result dimensions")

    if shap_result.probabilities.shape != (
        len(shap_result.customer_ids),
    ):
        raise ValueError("Invalid SHAP probability dimensions")

    probability = float(
        shap_result.probabilities[row_index]
    )

    if not np.isfinite(probability):
        raise ValueError("Non-finite model probability")

    if not 0 <= probability <= 1:
        raise ValueError("Invalid model probability")

    if not np.isclose(
        probability,
        lime_result.churn_probability,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError("Original model probability mismatch")

    aligned = align_shap_features(
        feature_names=shap_result.feature_names,
        values=shap_result.values[row_index],
        schema=schema,
    )

    shap_top = rank_shap_features(
        aligned,
        top_k,
    )

    contributions = lime_result.contributions

    if len(contributions) != top_k:
        raise ValueError("LIME feature count mismatch")

    lime_top = {}

    previous_magnitude = float("inf")

    for rank, item in enumerate(
        contributions,
        start=1,
    ):
        if item.rank != rank:
            raise ValueError("Invalid LIME feature rank")

        if item.feature_name not in aligned:
            raise ValueError("Unknown LIME feature")

        if item.feature_name in lime_top:
            raise ValueError("Duplicate LIME feature")

        if not np.isfinite(item.weight):
            raise ValueError("Non-finite LIME weight")

        magnitude = abs(item.weight)

        if magnitude > previous_magnitude + 1e-12:
            raise ValueError("Invalid LIME contribution order")

        previous_magnitude = magnitude

        lime_top[item.feature_name] = float(
            item.weight
        )

    features = build_feature_comparisons(
        shap_top,
        lime_top,
    )

    common = set(shap_top) & set(lime_top)

    union = set(shap_top) | set(lime_top)

    overlap_count = len(common)

    overlap_percentage = (
        100.0 * overlap_count / top_k
    )

    jaccard_similarity = (
        overlap_count / len(union)
    )

    comparable = [
        item
        for item in features
        if item.direction_agreement is not None
    ]

    matching = sum(
        item.direction_agreement is True
        for item in comparable
    )

    direction_percentage = (
        100.0 * matching / len(comparable)
        if comparable
        else None
    )

    shap_ranks = {
        name: rank
        for rank, name in enumerate(
            shap_top,
            start=1,
        )
    }

    lime_ranks = {
        name: rank
        for rank, name in enumerate(
            lime_top,
            start=1,
        )
    }

    rank_correlation = calculate_rank_correlation(
        shap_ranks,
        lime_ranks,
    )

    shap_dominant = next(iter(shap_top))

    lime_dominant = next(iter(lime_top))

    dominant_agreement = (
        shap_dominant == lime_dominant
    )

    if not np.isfinite(
        [
            lime_result.fidelity_r2,
            lime_result.approximation_error,
        ]
    ).all():
        raise ValueError("Non-finite LIME quality metrics")

    if lime_result.approximation_error < 0:
        raise ValueError("Invalid approximation error")

    logger.info(
        "Compared customer=%s overlap=%.2f%% "
        "dominant_agreement=%s",
        customer_id,
        overlap_percentage,
        dominant_agreement,
    )

    return CustomerExplanationComparison(
        customer_id=customer_id,
        risk_type=lime_result.risk_type,
        churn_probability=probability,
        top_k=top_k,
        shap_feature_count=len(shap_top),
        lime_feature_count=len(lime_top),
        overlap_count=overlap_count,
        overlap_percentage=overlap_percentage,
        jaccard_similarity=jaccard_similarity,
        comparable_direction_count=len(comparable),
        matching_direction_count=matching,
        direction_agreement_percentage=direction_percentage,
        rank_correlation=rank_correlation,
        shap_dominant_feature=shap_dominant,
        lime_dominant_feature=lime_dominant,
        dominant_feature_agreement=dominant_agreement,
        lime_fidelity_r2=lime_result.fidelity_r2,
        lime_approximation_error=(
            lime_result.approximation_error
        ),
        lime_classification_agreement=(
            lime_result.classification_agreement
        ),
        features=features,
    )


def compare_all_customers(
    shap_result: ShapExplanationResult,
    lime_results: tuple[LimeCustomerExplanation, ...],
    schema: LimeFeatureSchema,
    top_k: int,
) -> tuple[CustomerExplanationComparison, ...]:
    """Compare all supplied representative customer explanations."""

    if not lime_results:
        raise ValueError("No LIME explanations supplied")

    customer_ids = [
        item.customer_id
        for item in lime_results
    ]

    if len(set(customer_ids)) != len(customer_ids):
        raise ValueError("Duplicate comparison customers")

    return tuple(
        compare_customer_explanations(
            shap_result=shap_result,
            lime_result=item,
            schema=schema,
            top_k=top_k,
        )
        for item in lime_results
    )


def summarize_comparisons(
    comparisons: tuple[CustomerExplanationComparison, ...],
) -> dict[str, int | float | None]:
    """Calculate aggregate comparative explanation metrics."""

    if not comparisons:
        raise ValueError("No customer comparisons supplied")

    direction_scores = [
        item.direction_agreement_percentage
        for item in comparisons
        if item.direction_agreement_percentage is not None
    ]

    rank_scores = [
        item.rank_correlation
        for item in comparisons
        if item.rank_correlation is not None
    ]

    total_comparable = sum(
        item.comparable_direction_count
        for item in comparisons
    )

    total_matching = sum(
        item.matching_direction_count
        for item in comparisons
    )

    return {
        "customer_count": len(comparisons),
        "mean_overlap_count": float(
            np.mean([
                item.overlap_count
                for item in comparisons
            ])
        ),
        "mean_overlap_percentage": float(
            np.mean([
                item.overlap_percentage
                for item in comparisons
            ])
        ),
        "mean_jaccard_similarity": float(
            np.mean([
                item.jaccard_similarity
                for item in comparisons
            ])
        ),
        "mean_direction_agreement": (
            float(np.mean(direction_scores))
            if direction_scores
            else None
        ),
        "pooled_direction_agreement": (
            100.0 * total_matching / total_comparable
            if total_comparable
            else None
        ),
        "mean_rank_correlation": (
            float(np.mean(rank_scores))
            if rank_scores
            else None
        ),
        "dominant_feature_matches": sum(
            item.dominant_feature_agreement
            for item in comparisons
        ),
        "mean_lime_fidelity": float(
            np.mean([
                item.lime_fidelity_r2
                for item in comparisons
            ])
        ),
        "mean_lime_approximation_error": float(
            np.mean([
                item.lime_approximation_error
                for item in comparisons
            ])
        ),
        "lime_classification_matches": sum(
            item.lime_classification_agreement
            for item in comparisons
        ),
    }