"""Tests for customer segmentation profiling."""

import numpy as np
import pandas as pd
import pytest

from src.models.dataset import get_predictor_columns
from src.segmentation.profiling import (
    assign_segment_names,
    build_customer_assignments,
    build_segment_profiles,
    generate_customer_segmentation,
    validate_cluster_labels,
)


@pytest.fixture
def customer_dataset() -> pd.DataFrame:
    """Create representative historical customer features."""

    profiles = [
        {
            "recency_days": 295.0,
            "frequency": 2.0,
            "monetary_total": 376.70,
            "return_rate": 0.50,
            "engagement_score": 34.95,
            "purchase_frequency_trend": -0.0455,
        },
        {
            "recency_days": 56.0,
            "frequency": 1.0,
            "monetary_total": 304.10,
            "return_rate": 0.0,
            "engagement_score": 39.18,
            "purchase_frequency_trend": -1.0,
        },
        {
            "recency_days": 73.5,
            "frequency": 6.0,
            "monetary_total": 1989.625,
            "return_rate": 0.0028,
            "engagement_score": 70.78,
            "purchase_frequency_trend": -0.0237,
        },
        {
            "recency_days": 307.0,
            "frequency": 1.0,
            "monetary_total": 325.555,
            "return_rate": 0.0,
            "engagement_score": 27.69,
            "purchase_frequency_trend": -0.0368,
        },
    ]

    records = []

    customer_id = 10000

    for profile in profiles:

        for _ in range(5):

            row = {
                column: 1.0
                for column in get_predictor_columns()
            }

            row.update(profile)

            row["customer_id"] = customer_id

            row["prediction_date"] = pd.Timestamp(
                "2011-09-01"
            )

            records.append(row)

            customer_id += 1

    return pd.DataFrame(records)


@pytest.fixture
def labels() -> np.ndarray:
    """Create four equally sized cluster assignments."""

    return np.repeat(
        np.arange(4),
        5,
    )


@pytest.fixture
def segment_names() -> dict[int, str]:
    """Return expected business segment names."""

    return {
        0: "High-Return Customers",
        1: "Recent Declining Buyers",
        2: "High-Value Active Customers",
        3: "Dormant Low-Value Customers",
    }


def test_valid_cluster_labels(
    labels: np.ndarray,
) -> None:
    """Verify valid labels are preserved."""

    result = validate_cluster_labels(
        labels,
        20,
    )

    np.testing.assert_array_equal(
        result,
        labels,
    )


@pytest.mark.parametrize(
    "invalid_labels, message",
    [
        (
            np.array([[0, 1]]),
            "one-dimensional",
        ),
        (
            np.array([0, 1]),
            "counts do not match",
        ),
        (
            np.ones(20, dtype=float),
            "must be integers",
        ),
        (
            np.repeat([-1, 0], 10),
            "cannot be negative",
        ),
        (
            np.zeros(20, dtype=int),
            "At least two clusters",
        ),
    ],
)
def test_invalid_cluster_labels(
    invalid_labels: np.ndarray,
    message: str,
) -> None:
    """Reject invalid cluster assignments."""

    with pytest.raises(
        ValueError,
        match=message,
    ):
        validate_cluster_labels(
            invalid_labels,
            20,
        )


def test_profile_structure(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Verify statistical profile structure."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    assert profiles.shape == (4, 49)

    assert profiles["cluster_id"].tolist() == [
        0, 1, 2, 3,
    ]

    assert profiles["customer_count"].tolist() == [
        5, 5, 5, 5,
    ]

    for column in get_predictor_columns():

        assert f"{column}_mean" in profiles

        assert f"{column}_median" in profiles


def test_customer_share(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Verify customer population distribution."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    assert profiles["customer_count"].sum() == 20

    assert np.isclose(
        profiles["customer_share_pct"].sum(),
        100.0,
    )

    np.testing.assert_allclose(
        profiles["customer_share_pct"],
        [25.0, 25.0, 25.0, 25.0],
    )


def test_revenue_integrity(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Verify historical revenue aggregation."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    assert np.isclose(
        profiles["historical_revenue"].sum(),
        customer_dataset["monetary_total"].sum(),
    )

    assert np.isclose(
        profiles["revenue_share_pct"].sum(),
        100.0,
    )


def test_profile_statistics(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Verify actual cluster statistics."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    ).set_index("cluster_id")

    assert np.isclose(
        profiles.loc[0, "return_rate_median"],
        0.50,
    )

    assert np.isclose(
        profiles.loc[2, "monetary_total_median"],
        1989.625,
    )

    assert np.isclose(
        profiles.loc[3, "recency_days_mean"],
        307.0,
    )


def test_profile_quartiles(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Verify profile quartile calculations."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    for column in [
        "monetary_total",
        "engagement_score",
    ]:

        assert (
            profiles[f"{column}_q25"]
            <= profiles[f"{column}_median"]
        ).all()

        assert (
            profiles[f"{column}_median"]
            <= profiles[f"{column}_q75"]
        ).all()


def test_zero_revenue(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Reject zero total historical revenue."""

    customer_dataset["monetary_total"] = 0.0

    with pytest.raises(
        ValueError,
        match="revenue must be positive",
    ):
        build_segment_profiles(
            customer_dataset,
            labels,
        )


def test_business_names(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Verify behavior-based business names."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    assert assign_segment_names(
        profiles
    ) == segment_names


def test_permuted_cluster_ids(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Ensure naming does not depend on fixed cluster IDs."""

    permutation = {
        0: 3,
        1: 2,
        2: 0,
        3: 1,
    }

    changed_labels = np.array([
        permutation[int(label)]
        for label in labels
    ])

    profiles = build_segment_profiles(
        customer_dataset,
        changed_labels,
    )

    expected = {
        permutation[key]: value
        for key, value in segment_names.items()
    }

    assert assign_segment_names(
        profiles
    ) == expected


def test_missing_profile_columns(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Reject incomplete profile statistics."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    with pytest.raises(
        ValueError,
        match="Missing profile columns",
    ):
        assign_segment_names(
            profiles.drop(
                columns=["return_rate_median"]
            )
        )


def test_invalid_profile_count(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Reject unsupported cluster counts for naming."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    with pytest.raises(
        ValueError,
        match="requires four clusters",
    ):
        assign_segment_names(
            profiles.iloc[:3]
        )


def test_duplicate_profile_ids(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Reject duplicate profile identifiers."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    profiles["cluster_id"] = 0

    with pytest.raises(
        ValueError,
        match="Duplicate cluster",
    ):
        assign_segment_names(profiles)


def test_invalid_profile_statistics(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Reject non-finite profile statistics."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    profiles.loc[
        0,
        "return_rate_median",
    ] = np.nan

    with pytest.raises(
        ValueError,
        match="Invalid profile statistics",
    ):
        assign_segment_names(profiles)


def test_non_declining_cluster(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Reject unsupported declining-buyer interpretation."""

    profiles = build_segment_profiles(
        customer_dataset,
        labels,
    )

    profiles.loc[
        profiles["cluster_id"].eq(1),
        "purchase_frequency_trend_median",
    ] = 0.5

    with pytest.raises(
        ValueError,
        match="does not exhibit declining",
    ):
        assign_segment_names(profiles)


def test_customer_assignments(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Verify customer-level assignment records."""

    result = build_customer_assignments(
        customer_dataset,
        labels,
        segment_names,
    )

    assert result.shape == (20, 4)

    assert result["customer_id"].is_unique

    assert not result.isna().any().any()

    assert result["segment_name"].nunique() == 4

    pd.testing.assert_series_equal(
        result["customer_id"],
        customer_dataset["customer_id"],
    )


def test_missing_segment_name(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Reject incomplete business name mappings."""

    segment_names.pop(0)

    with pytest.raises(
        ValueError,
        match="do not match",
    ):
        build_customer_assignments(
            customer_dataset,
            labels,
            segment_names,
        )


def test_empty_segment_name(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Reject empty business names."""

    segment_names[0] = ""

    with pytest.raises(
        ValueError,
        match="Invalid business segment name",
    ):
        build_customer_assignments(
            customer_dataset,
            labels,
            segment_names,
        )


def test_duplicate_segment_names(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Reject duplicate business names."""

    segment_names[0] = segment_names[1]

    with pytest.raises(
        ValueError,
        match="Duplicate business segment names",
    ):
        build_customer_assignments(
            customer_dataset,
            labels,
            segment_names,
        )


def test_complete_segmentation(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> None:
    """Verify complete profiling and labeling workflow."""

    assignments, profiles, names = (
        generate_customer_segmentation(
            customer_dataset,
            labels,
        )
    )

    assert assignments.shape == (20, 4)

    assert profiles.shape == (4, 50)

    assert names == segment_names

    assert set(assignments["segment_name"]) == set(
        profiles["segment_name"]
    )


def test_input_not_modified(
    customer_dataset: pd.DataFrame,
    labels: np.ndarray,
) -> None:
    """Ensure original historical features remain unchanged."""

    original = customer_dataset.copy(deep=True)

    original_labels = labels.copy()

    generate_customer_segmentation(
        customer_dataset,
        labels,
    )

    pd.testing.assert_frame_equal(
        customer_dataset,
        original,
    )

    np.testing.assert_array_equal(
        labels,
        original_labels,
    )