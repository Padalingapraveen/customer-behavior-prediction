"""Generate statistical and business-oriented customer profiles."""

import numpy as np
import pandas as pd

from src.models.dataset import get_predictor_columns
from src.segmentation.dataset import (
    validate_segmentation_dataset,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_cluster_labels(
    labels: np.ndarray,
    n_customers: int,
) -> np.ndarray:
    """Validate customer cluster assignments."""

    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError(
            "Cluster labels must be one-dimensional"
        )

    if len(labels) != n_customers:
        raise ValueError(
            "Cluster labels and customer counts do not match"
        )

    if not np.issubdtype(
        labels.dtype,
        np.integer,
    ):
        raise ValueError(
            "Cluster labels must be integers"
        )

    if (labels < 0).any():
        raise ValueError(
            "Cluster labels cannot be negative"
        )

    if len(np.unique(labels)) < 2:
        raise ValueError(
            "At least two clusters are required"
        )

    return labels.copy()


def build_segment_profiles(
    dataset: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Generate statistical profiles for customer clusters."""

    validate_segmentation_dataset(dataset)

    labels = validate_cluster_labels(
        labels,
        len(dataset),
    )

    predictors = get_predictor_columns()

    data = dataset.copy(deep=True)

    data["cluster_id"] = labels

    grouped = data.groupby(
        "cluster_id",
        sort=True,
    )

    counts = grouped.size()

    revenue = grouped["monetary_total"].sum()

    total_revenue = float(revenue.sum())

    if not np.isfinite(total_revenue):
        raise ValueError(
            "Historical revenue must be finite"
        )

    if total_revenue <= 0:
        raise ValueError(
            "Historical revenue must be positive"
        )

    if (revenue < 0).any():
        raise ValueError(
            "Segment revenue cannot be negative"
        )

    profiles = pd.DataFrame({
        "customer_count": counts,
        "customer_share_pct": (
            counts / len(data) * 100
        ),
        "historical_revenue": revenue,
        "revenue_share_pct": (
            revenue / total_revenue * 100
        ),
    })

    means = grouped[predictors].mean()

    means = means.add_suffix("_mean")

    medians = grouped[predictors].median()

    medians = medians.add_suffix("_median")

    profiles = profiles.join(means)

    profiles = profiles.join(medians)

    for column in [
        "monetary_total",
        "engagement_score",
    ]:

        profiles[f"{column}_q25"] = (
            grouped[column].quantile(0.25)
        )

        profiles[f"{column}_q75"] = (
            grouped[column].quantile(0.75)
        )

    profiles = profiles.reset_index()

    if not np.isfinite(
        profiles.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Segment profiles contain non-finite values"
        )

    if profiles["customer_count"].sum() != len(data):
        raise RuntimeError(
            "Segment customer count mismatch"
        )

    if not np.isclose(
        profiles["customer_share_pct"].sum(),
        100.0,
    ):
        raise RuntimeError(
            "Invalid customer share distribution"
        )

    if not np.isclose(
        profiles["revenue_share_pct"].sum(),
        100.0,
    ):
        raise RuntimeError(
            "Invalid revenue share distribution"
        )

    logger.info(
        "Generated %d statistical customer profiles",
        len(profiles),
    )

    return profiles


def assign_segment_names(
    profiles: pd.DataFrame,
) -> dict[int, str]:
    """Assign business names using measured cluster characteristics."""

    required = {
        "cluster_id",
        "return_rate_median",
        "monetary_total_median",
        "frequency_median",
        "engagement_score_median",
        "recency_days_median",
        "purchase_frequency_trend_median",
    }

    missing = required.difference(
        profiles.columns
    )

    if missing:
        raise ValueError(
            f"Missing profile columns: {sorted(missing)}"
        )

    if len(profiles) != 4:
        raise ValueError(
            "Business labeling requires four clusters"
        )

    if profiles["cluster_id"].duplicated().any():
        raise ValueError(
            "Duplicate cluster identifiers"
        )

    if not pd.api.types.is_integer_dtype(
        profiles["cluster_id"]
    ):
        raise ValueError(
            "Cluster identifiers must be integers"
        )

    if (profiles["cluster_id"] < 0).any():
        raise ValueError(
            "Cluster identifiers cannot be negative"
        )

    if not np.isfinite(
        profiles[sorted(required)].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Invalid profile statistics"
        )

    remaining = profiles.set_index(
        "cluster_id"
    ).sort_index().copy()

    names: dict[int, str] = {}

    # Identify the cluster with the highest return rate.
    high_return = int(
        remaining["return_rate_median"].idxmax()
    )

    names[high_return] = (
        "High-Return Customers"
    )

    remaining = remaining.drop(
        index=high_return
    )

    # Identify customers with the strongest historical value.
    high_value = int(
        remaining.sort_values(
            [
                "monetary_total_median",
                "frequency_median",
                "engagement_score_median",
            ],
            ascending=False,
        ).index[0]
    )

    names[high_value] = (
        "High-Value Active Customers"
    )

    remaining = remaining.drop(
        index=high_value
    )

    # Identify the least recently active customer group.
    dormant = int(
        remaining.sort_values(
            [
                "recency_days_median",
                "engagement_score_median",
            ],
            ascending=[False, True],
        ).index[0]
    )

    names[dormant] = (
        "Dormant Low-Value Customers"
    )

    remaining = remaining.drop(
        index=dormant
    )

    # The remaining cluster must exhibit a declining trend.
    declining = int(remaining.index[0])

    if remaining.loc[
        declining,
        "purchase_frequency_trend_median",
    ] >= 0:
        raise ValueError(
            "Remaining cluster does not exhibit declining purchases"
        )

    names[declining] = (
        "Recent Declining Buyers"
    )

    logger.info(
        "Assigned business segment names: %s",
        names,
    )

    return names


def build_customer_assignments(
    dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> pd.DataFrame:
    """Create customer-level segment assignment records."""

    validate_segmentation_dataset(dataset)

    labels = validate_cluster_labels(
        labels,
        len(dataset),
    )

    if set(np.unique(labels)) != set(
        segment_names
    ):
        raise ValueError(
            "Segment names do not match cluster labels"
        )

    if any(
        not isinstance(name, str)
        or not name.strip()
        for name in segment_names.values()
    ):
        raise ValueError(
            "Invalid business segment name"
        )

    if len(set(segment_names.values())) != len(
        segment_names
    ):
        raise ValueError(
            "Duplicate business segment names"
        )

    assignments = dataset[
        [
            "customer_id",
            "prediction_date",
        ]
    ].copy()

    assignments["cluster_id"] = labels

    assignments["segment_name"] = (
        assignments["cluster_id"].map(
            segment_names
        )
    )

    if assignments.isna().any().any():
        raise RuntimeError(
            "Incomplete customer assignments"
        )

    if not assignments["customer_id"].is_unique:
        raise RuntimeError(
            "Duplicate customer assignments"
        )

    logger.info(
        "Generated %d customer segment assignments",
        len(assignments),
    )

    return assignments


def generate_customer_segmentation(
    dataset: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    """Generate named profiles and customer assignments."""

    profiles = build_segment_profiles(
        dataset,
        labels,
    )

    names = assign_segment_names(
        profiles
    )

    profiles.insert(
        1,
        "segment_name",
        profiles["cluster_id"].map(names),
    )

    assignments = build_customer_assignments(
        dataset,
        labels,
        names,
    )

    return assignments, profiles, names