"""Tests for customer segmentation model comparison."""

import numpy as np
import pandas as pd
import pytest

from src.segmentation.comparison import (
    combine_comparisons,
    compare_segmentation_models,
    rank_candidates,
    select_best_candidate,
)
from src.segmentation.dataset import (
    get_segmentation_columns,
)
from src.segmentation import gmm_model, kmeans_model
from src.utils.config import load_config


@pytest.fixture
def kmeans_results() -> pd.DataFrame:
    """Create representative K-Means results."""

    return pd.DataFrame({
        "algorithm": ["kmeans", "kmeans"],
        "n_clusters": [2, 4],
        "n_customers": [100, 100],
        "silhouette_score": [0.34, 0.37],
        "davies_bouldin_index": [1.24, 1.00],
        "iteration_limit_reached": [False, False],
        "inertia": [500.0, 300.0],
    })


@pytest.fixture
def gmm_results() -> pd.DataFrame:
    """Create representative GMM results."""

    return pd.DataFrame({
        "algorithm": ["gmm", "gmm"],
        "n_clusters": [2, 9],
        "n_customers": [100, 100],
        "silhouette_score": [0.33, 0.03],
        "davies_bouldin_index": [1.27, 2.71],
        "converged": [True, True],
        "bic": [5000.0, -1000.0],
    })


def test_combine_comparisons(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Verify unified comparison structure."""

    result = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    assert len(result) == 4

    assert set(result["algorithm"]) == {
        "kmeans",
        "gmm",
    }

    assert result["eligible"].all()

    assert "inertia" in result.columns

    assert "bic" in result.columns


def test_candidate_ranking(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Verify ranking by common clustering metrics."""

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    ranked = rank_candidates(comparison)

    assert ranked["rank"].tolist() == [
        1, 2, 3, 4,
    ]

    assert ranked.iloc[0]["algorithm"] == "kmeans"

    assert ranked.iloc[0]["n_clusters"] == 4


def test_select_best_candidate(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Verify selection of the strongest candidate."""

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    best = select_best_candidate(comparison)

    assert best["algorithm"] == "kmeans"

    assert best["n_clusters"] == 4


def test_gmm_can_win(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Ensure selection is not hardcoded to K-Means."""

    gmm_results.loc[
        0, "silhouette_score"
    ] = 0.80

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    best = select_best_candidate(comparison)

    assert best["algorithm"] == "gmm"

    assert best["n_clusters"] == 2


def test_exclude_non_converged(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Exclude candidates that failed convergence checks."""

    kmeans_results.loc[
        1, "iteration_limit_reached"
    ] = True

    gmm_results.loc[
        0, "converged"
    ] = False

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    ranked = rank_candidates(comparison)

    assert len(ranked) == 2

    assert ranked.iloc[0]["n_clusters"] == 2


def test_no_eligible_candidates(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject comparison without eligible candidates."""

    kmeans_results[
        "iteration_limit_reached"
    ] = True

    gmm_results["converged"] = False

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    with pytest.raises(
        RuntimeError,
        match="No eligible",
    ):
        rank_candidates(comparison)


def test_davies_bouldin_tiebreaker(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Prefer lower DB index when silhouettes are equal."""

    gmm_results.loc[
        0, "silhouette_score"
    ] = 0.37

    gmm_results.loc[
        0, "davies_bouldin_index"
    ] = 0.80

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    best = select_best_candidate(comparison)

    assert best["algorithm"] == "gmm"


def test_cluster_count_tiebreaker(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Prefer fewer clusters when both metrics are equal."""

    gmm_results.loc[
        0, "silhouette_score"
    ] = 0.37

    gmm_results.loc[
        0, "davies_bouldin_index"
    ] = 1.00

    comparison = combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    best = select_best_candidate(comparison)

    assert best["n_clusters"] == 2


def test_empty_comparison(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject empty algorithm results."""

    with pytest.raises(
        ValueError,
        match="Empty",
    ):
        combine_comparisons(
            kmeans_results.iloc[:0],
            gmm_results,
        )


def test_missing_columns(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject incomplete evaluation results."""

    with pytest.raises(
        ValueError,
        match="Missing comparison columns",
    ):
        combine_comparisons(
            kmeans_results.drop(
                columns=["silhouette_score"]
            ),
            gmm_results,
        )


def test_invalid_algorithm(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject inconsistent algorithm identifiers."""

    kmeans_results["algorithm"] = "unknown"

    with pytest.raises(
        ValueError,
        match="Invalid algorithm",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


def test_duplicate_candidates(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject repeated candidate cluster counts."""

    kmeans_results["n_clusters"] = 2

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_metrics(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
    value: float,
) -> None:
    """Reject non-finite evaluation metrics."""

    kmeans_results.loc[
        0, "silhouette_score"
    ] = value

    with pytest.raises(
        ValueError,
        match="Non-finite",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


def test_invalid_silhouette(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject out-of-range silhouette values."""

    kmeans_results.loc[
        0, "silhouette_score"
    ] = 1.5

    with pytest.raises(
        ValueError,
        match="Invalid silhouette",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


def test_invalid_davies_bouldin(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject negative Davies-Bouldin values."""

    gmm_results.loc[
        0, "davies_bouldin_index"
    ] = -1.0

    with pytest.raises(
        ValueError,
        match="Invalid Davies-Bouldin",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


def test_different_customer_counts(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject comparisons across different sample counts."""

    gmm_results["n_customers"] = 90

    with pytest.raises(
        ValueError,
        match="different customer counts",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


def test_missing_convergence_status(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject missing convergence information."""

    with pytest.raises(
        ValueError,
        match="Missing convergence",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results.drop(
                columns=["converged"]
            ),
        )


def test_invalid_convergence_status(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Reject non-boolean convergence values."""

    gmm_results["converged"] = "True"

    with pytest.raises(
        ValueError,
        match="Invalid convergence",
    ):
        combine_comparisons(
            kmeans_results,
            gmm_results,
        )


def test_input_not_modified(
    kmeans_results: pd.DataFrame,
    gmm_results: pd.DataFrame,
) -> None:
    """Preserve original experiment results."""

    original_kmeans = kmeans_results.copy(
        deep=True
    )

    original_gmm = gmm_results.copy(
        deep=True
    )

    combine_comparisons(
        kmeans_results,
        gmm_results,
    )

    pd.testing.assert_frame_equal(
        kmeans_results,
        original_kmeans,
    )

    pd.testing.assert_frame_equal(
        gmm_results,
        original_gmm,
    )


def test_complete_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify actual algorithm comparison on synthetic data."""

    config = load_config()

    config["segmentation"]["cluster_search"] = {
        "min_clusters": 2,
        "max_clusters": 4,
    }

    config["segmentation"]["kmeans"]["n_init"] = 3

    config["segmentation"]["gmm"]["n_init"] = 2

    monkeypatch.setattr(
        kmeans_model,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        gmm_model,
        "load_config",
        lambda: config,
    )

    rng = np.random.default_rng(42)

    groups = [
        rng.normal(
            loc=center,
            scale=center * 0.03,
            size=(40, 8),
        )
        for center in [10.0, 100.0, 1000.0]
    ]

    X = pd.DataFrame(
        np.vstack(groups),
        columns=get_segmentation_columns(),
    )

    original = X.copy(deep=True)

    comparison, selected, models = (
        compare_segmentation_models(X)
    )

    assert len(comparison) == 6

    assert comparison["selected"].sum() == 1

    assert set(models) == {
        "kmeans",
        "gmm",
    }

    best = select_best_candidate(comparison)

    selected_row = comparison.loc[
        comparison["selected"]
    ].iloc[0]

    assert selected_row["algorithm"] == best[
        "algorithm"
    ]

    assert selected_row["n_clusters"] == best[
        "n_clusters"
    ]

    labels = selected.predict(X)

    assert len(labels) == len(X)

    assert len(np.unique(labels)) == best[
        "n_clusters"
    ]

    pd.testing.assert_frame_equal(
        X,
        original,
    )