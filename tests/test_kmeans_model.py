"""Unit tests for K-Means customer segmentation."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.segmentation import kmeans_model
from src.segmentation.dataset import (
    get_segmentation_columns,
)
from src.segmentation.kmeans_model import (
    build_kmeans,
    build_kmeans_pipeline,
    evaluate_kmeans_candidates,
    get_cluster_candidates,
)
from src.utils.config import load_config


@pytest.fixture
def customer_inputs() -> pd.DataFrame:
    """Create reproducible behavioral customer groups."""

    rng = np.random.default_rng(42)

    groups = []

    for center in [10.0, 100.0, 1000.0]:

        values = rng.normal(
            loc=center,
            scale=center * 0.03,
            size=(40, 8),
        )

        groups.append(values)

    X = pd.DataFrame(
        np.vstack(groups),
        columns=get_segmentation_columns(),
    )

    return X


@pytest.fixture
def search_config(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Use a smaller candidate search during testing."""

    config = load_config()

    config["segmentation"]["cluster_search"] = {
        "min_clusters": 2,
        "max_clusters": 4,
    }

    config["segmentation"]["kmeans"]["n_init"] = 3

    monkeypatch.setattr(
        kmeans_model,
        "load_config",
        lambda: config,
    )

    return config


def test_cluster_candidates() -> None:
    """Verify the configured production search range."""

    assert get_cluster_candidates() == list(
        range(2, 11)
    )


@pytest.mark.parametrize(
    "minimum, maximum",
    [
        (1, 10),
        (5, 3),
        (2.5, 10),
        (2, "10"),
        (True, 10),
    ],
)
def test_invalid_cluster_range(
    minimum: Any,
    maximum: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject invalid candidate search ranges."""

    config = load_config()

    config["segmentation"]["cluster_search"] = {
        "min_clusters": minimum,
        "max_clusters": maximum,
    }

    monkeypatch.setattr(
        kmeans_model,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        get_cluster_candidates()


def test_build_kmeans() -> None:
    """Verify configured K-Means parameters."""

    model = build_kmeans(4)

    config = load_config()

    settings = config["segmentation"]["kmeans"]

    assert isinstance(model, KMeans)

    assert model.n_clusters == 4

    assert model.n_init == settings["n_init"]

    assert model.max_iter == settings["max_iter"]

    assert model.random_state == config[
        "project"
    ]["random_seed"]


@pytest.mark.parametrize(
    "n_clusters",
    [0, 1, -1, 2.5, True],
)
def test_invalid_cluster_count(
    n_clusters: Any,
) -> None:
    """Reject invalid K-Means cluster counts."""

    with pytest.raises(ValueError):
        build_kmeans(n_clusters)


def test_kmeans_pipeline(
    customer_inputs: pd.DataFrame,
) -> None:
    """Verify complete preprocessing and clustering."""

    pipeline = build_kmeans_pipeline(3)

    with threadpool_limits(limits=1):

        labels = pipeline.fit_predict(
            customer_inputs
        )

    assert len(labels) == len(customer_inputs)

    assert len(np.unique(labels)) == 3

    assert list(pipeline.named_steps) == [
        "preprocessing",
        "model",
    ]


def test_candidate_search(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Evaluate all configured candidate cluster counts."""

    comparison, pipeline = (
        evaluate_kmeans_candidates(
            customer_inputs
        )
    )

    assert len(comparison) == 3

    assert comparison["n_clusters"].tolist() == [
        2, 3, 4,
    ]

    assert comparison["algorithm"].eq(
        "kmeans"
    ).all()

    assert comparison["n_customers"].eq(
        len(customer_inputs)
    ).all()

    assert comparison["silhouette_score"].between(
        -1,
        1,
    ).all()

    assert (
        comparison["davies_bouldin_index"] >= 0
    ).all()

    assert (
        comparison["inertia"] >= 0
    ).all()

    assert (
        comparison["training_seconds"] >= 0
    ).all()

    labels = pipeline.predict(customer_inputs)

    assert len(labels) == len(customer_inputs)


def test_cluster_size_integrity(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify all customers appear in cluster distributions."""

    comparison, _ = evaluate_kmeans_candidates(
        customer_inputs
    )

    for _, row in comparison.iterrows():

        sizes = json.loads(
            row["cluster_sizes"]
        )

        assert sum(sizes.values()) == len(
            customer_inputs
        )

        assert len(sizes) == row["n_clusters"]

        assert min(sizes.values()) == row[
            "min_cluster_size"
        ]

        assert max(sizes.values()) == row[
            "max_cluster_size"
        ]


def test_best_candidate_selection(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify provisional selection follows ranking rules."""

    comparison, pipeline = (
        evaluate_kmeans_candidates(
            customer_inputs
        )
    )

    eligible = comparison.loc[
        ~comparison["iteration_limit_reached"]
    ]

    expected = eligible.sort_values(
        [
            "silhouette_score",
            "davies_bouldin_index",
            "n_clusters",
        ],
        ascending=[False, True, True],
    ).iloc[0]

    assert pipeline.named_steps[
        "model"
    ].n_clusters == expected["n_clusters"]


def test_insufficient_customers(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Reject insufficient customer observations."""

    with pytest.raises(
        ValueError,
        match="Customer count must exceed",
    ):
        evaluate_kmeans_candidates(
            customer_inputs.iloc[:4]
        )


def test_insufficient_distinct_customers(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Reject insufficient distinct customer observations."""

    frame = pd.concat(
        [customer_inputs.iloc[[0]]] * 20,
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient distinct",
    ):
        evaluate_kmeans_candidates(frame)


def test_reproducibility(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify reproducible clustering with a fixed seed."""

    first, first_model = (
        evaluate_kmeans_candidates(
            customer_inputs
        )
    )

    second, second_model = (
        evaluate_kmeans_candidates(
            customer_inputs
        )
    )

    pd.testing.assert_frame_equal(
        first.drop(columns=["training_seconds"]),
        second.drop(columns=["training_seconds"]),
    )

    np.testing.assert_array_equal(
        first_model.predict(customer_inputs),
        second_model.predict(customer_inputs),
    )


def test_input_not_modified(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Ensure clustering preserves original inputs."""

    original = customer_inputs.copy(deep=True)

    evaluate_kmeans_candidates(customer_inputs)

    pd.testing.assert_frame_equal(
        customer_inputs,
        original,
    )


def test_pipeline_serialization(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify the fitted clustering pipeline is reusable."""

    _, pipeline = evaluate_kmeans_candidates(
        customer_inputs
    )

    expected = pipeline.predict(
        customer_inputs
    )

    path = tmp_path / "kmeans.joblib"

    joblib.dump(pipeline, path)

    restored = joblib.load(path)

    actual = restored.predict(
        customer_inputs
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_iteration_limit(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Reject selection when all models reach their limit."""

    search_config["segmentation"][
        "kmeans"
    ]["max_iter"] = 1

    with pytest.raises(
        RuntimeError,
        match="iteration limit",
    ):
        evaluate_kmeans_candidates(
            customer_inputs
        )