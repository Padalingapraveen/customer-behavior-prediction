"""Unit tests for Gaussian mixture customer segmentation."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from src.segmentation import gmm_model, kmeans_model
from src.segmentation.dataset import (
    get_segmentation_columns,
)
from src.segmentation.gmm_model import (
    build_gmm,
    build_gmm_pipeline,
    evaluate_gmm_candidates,
)
from src.utils.config import load_config


@pytest.fixture
def customer_inputs() -> pd.DataFrame:
    """Create reproducible customer groups."""

    rng = np.random.default_rng(42)

    groups = []

    for center in [10.0, 100.0, 1000.0]:

        values = rng.normal(
            loc=center,
            scale=center * 0.03,
            size=(40, 8),
        )

        groups.append(values)

    return pd.DataFrame(
        np.vstack(groups),
        columns=get_segmentation_columns(),
    )


@pytest.fixture
def search_config(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Configure a smaller search for unit testing."""

    config = load_config()

    config["segmentation"]["cluster_search"] = {
        "min_clusters": 2,
        "max_clusters": 4,
    }

    config["segmentation"]["gmm"]["n_init"] = 2

    monkeypatch.setattr(
        gmm_model,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        kmeans_model,
        "load_config",
        lambda: config,
    )

    return config


def test_build_gmm() -> None:
    """Verify configured GMM parameters."""

    model = build_gmm(3)

    config = load_config()

    settings = config["segmentation"]["gmm"]

    assert isinstance(model, GaussianMixture)

    assert model.n_components == 3

    assert model.covariance_type == settings[
        "covariance_type"
    ]

    assert model.n_init == settings["n_init"]

    assert model.max_iter == settings["max_iter"]

    assert model.tol == settings["tol"]

    assert model.reg_covar == settings["reg_covar"]

    assert model.random_state == config[
        "project"
    ]["random_seed"]


@pytest.mark.parametrize(
    "n_components",
    [0, 1, -1, 2.5, True],
)
def test_invalid_component_count(
    n_components: Any,
) -> None:
    """Reject invalid component counts."""

    with pytest.raises(ValueError):
        build_gmm(n_components)


def test_gmm_pipeline(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify preprocessing and GMM integration."""

    pipeline = build_gmm_pipeline(3)

    with threadpool_limits(limits=1):

        pipeline.fit(customer_inputs)

        labels = pipeline.predict(
            customer_inputs
        )

    assert len(labels) == len(customer_inputs)

    assert len(np.unique(labels)) == 3

    assert list(pipeline.named_steps) == [
        "preprocessing",
        "model",
    ]


def test_membership_probabilities(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify valid probabilistic cluster membership."""

    pipeline = build_gmm_pipeline(3)

    with threadpool_limits(limits=1):

        pipeline.fit(customer_inputs)

        probabilities = pipeline.predict_proba(
            customer_inputs
        )

        labels = pipeline.predict(
            customer_inputs
        )

    assert probabilities.shape == (
        len(customer_inputs),
        3,
    )

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(customer_inputs)),
    )

    np.testing.assert_array_equal(
        probabilities.argmax(axis=1),
        labels,
    )


def test_candidate_search(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify configured candidate evaluation."""

    comparison, pipeline = (
        evaluate_gmm_candidates(
            customer_inputs
        )
    )

    assert comparison["n_clusters"].tolist() == [
        2, 3, 4,
    ]

    assert comparison["algorithm"].eq(
        "gmm"
    ).all()

    assert comparison["n_customers"].eq(
        len(customer_inputs)
    ).all()

    assert np.isfinite(
        comparison[["aic", "bic"]].to_numpy()
    ).all()

    assert comparison["silhouette_score"].between(
        -1,
        1,
    ).all()

    assert (
        comparison["davies_bouldin_index"] >= 0
    ).all()

    assert (
        comparison["training_seconds"] >= 0
    ).all()

    assert pipeline.named_steps[
        "model"
    ].converged_


def test_best_candidate_selection(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify lowest BIC selection among converged models."""

    comparison, pipeline = (
        evaluate_gmm_candidates(
            customer_inputs
        )
    )

    expected = comparison.loc[
        comparison["converged"]
    ].sort_values(
        [
            "bic",
            "silhouette_score",
            "davies_bouldin_index",
            "n_clusters",
        ],
        ascending=[
            True,
            False,
            True,
            True,
        ],
    ).iloc[0]

    assert pipeline.named_steps[
        "model"
    ].n_components == expected["n_clusters"]


def test_cluster_size_integrity(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify every customer belongs to a cluster."""

    comparison, _ = evaluate_gmm_candidates(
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


def test_membership_statistics(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify reported membership statistics."""

    comparison, _ = evaluate_gmm_candidates(
        customer_inputs
    )

    assert comparison[
        "mean_membership_probability"
    ].between(0, 1).all()

    assert comparison[
        "min_membership_probability"
    ].between(0, 1).all()

    assert (
        comparison["mean_membership_probability"]
        >= comparison["min_membership_probability"]
    ).all()


def test_insufficient_customers(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Reject insufficient customer observations."""

    with pytest.raises(
        ValueError,
        match="Customer count must exceed",
    ):
        evaluate_gmm_candidates(
            customer_inputs.iloc[:4]
        )


def test_insufficient_distinct_customers(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Reject insufficient distinct observations."""

    frame = pd.concat(
        [customer_inputs.iloc[[0]]] * 20,
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient distinct",
    ):
        evaluate_gmm_candidates(frame)


def test_reproducibility(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify reproducibility using the configured seed."""

    first, first_model = (
        evaluate_gmm_candidates(
            customer_inputs
        )
    )

    second, second_model = (
        evaluate_gmm_candidates(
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

    np.testing.assert_allclose(
        first_model.predict_proba(customer_inputs),
        second_model.predict_proba(customer_inputs),
    )


def test_input_not_modified(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Ensure clustering preserves source data."""

    original = customer_inputs.copy(deep=True)

    evaluate_gmm_candidates(customer_inputs)

    pd.testing.assert_frame_equal(
        customer_inputs,
        original,
    )


def test_pipeline_serialization(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify fitted GMM persistence and restoration."""

    _, pipeline = evaluate_gmm_candidates(
        customer_inputs
    )

    expected_labels = pipeline.predict(
        customer_inputs
    )

    expected_probabilities = pipeline.predict_proba(
        customer_inputs
    )

    path = tmp_path / "gmm.joblib"

    joblib.dump(pipeline, path)

    restored = joblib.load(path)

    np.testing.assert_array_equal(
        restored.predict(customer_inputs),
        expected_labels,
    )

    np.testing.assert_allclose(
        restored.predict_proba(customer_inputs),
        expected_probabilities,
    )


def test_model_parameters_finite(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Verify valid fitted mixture parameters."""

    _, pipeline = evaluate_gmm_candidates(
        customer_inputs
    )

    model = pipeline.named_steps["model"]

    assert np.isfinite(model.means_).all()

    assert np.isfinite(model.covariances_).all()

    assert np.isfinite(model.weights_).all()

    assert (model.weights_ > 0).all()

    np.testing.assert_allclose(
        model.weights_.sum(),
        1.0,
    )


def test_non_converged_candidates(
    customer_inputs: pd.DataFrame,
    search_config: dict[str, Any],
) -> None:
    """Reject selection when no candidates converge."""

    search_config["segmentation"]["gmm"][
        "max_iter"
    ] = 1

    with pytest.warns(UserWarning):

        with pytest.raises(
            RuntimeError,
            match="No GMM candidates converged",
        ):
            evaluate_gmm_candidates(
                customer_inputs
            )