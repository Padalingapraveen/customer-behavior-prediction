"""Integration tests using the actual trained serving models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesRegressor

from api.model_registry import (
    ModelRegistry,
    load_model_registry,
    validate_churn_pipeline,
    validate_clv_pipeline,
)
from api.schemas.metadata import ModelMetadataResponse
from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    CustomerFeatures,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.utils.config import get_project_path, load_config


@pytest.fixture(scope="module")
def artifact_root() -> Path:
    """Return the configured artifact directory."""

    config = load_config()

    return get_project_path(
        config["paths"]["model_artifacts"]
    )


@pytest.fixture(scope="module")
def models(artifact_root: Path) -> ModelRegistry:
    """Load the actual models and protect existing artifacts."""

    paths = sorted(
        path
        for path in artifact_root.rglob("*")
        if path.is_file()
    )

    protected = calculate_file_hashes(paths)

    try:
        yield load_model_registry(artifact_root)

    finally:
        verify_file_integrity(protected)

        current = {
            path.resolve()
            for path in artifact_root.rglob("*")
            if path.is_file()
        }

        assert current == {
            path.resolve()
            for path in paths
        }


@pytest.fixture
def customer() -> CustomerFeatures:
    """Return valid synthetic historical customer features."""

    return CustomerFeatures(
        recency_days=30,
        frequency=12,
        monetary_total=1500.0,
        monetary_average=125.0,
        historical_clv=1400.0,
        average_basket_size=8.0,
        purchase_frequency_trend=0.1,
        purchase_gap_variance=25.0,
        return_rate=0.02,
        seasonal_concentration=0.35,
        discount_sensitivity=0.15,
        engagement_score=70.0,
        affinity_seasonal=0.10,
        affinity_toys_games=0.10,
        affinity_bags_accessories=0.10,
        affinity_kitchen_dining=0.20,
        affinity_garden_outdoor=0.05,
        affinity_home_decor=0.25,
        affinity_gifts_stationery=0.10,
        affinity_other=0.10,
        country="United Kingdom",
    )


@pytest.fixture
def features(customer: CustomerFeatures) -> pd.DataFrame:
    """Construct the exact model input feature frame."""

    return pd.DataFrame(
        [customer.to_model_features()],
        columns=list(MODEL_FEATURE_COLUMNS),
    )


def test_actual_registry(models: ModelRegistry) -> None:
    """Verify both selected pipelines are available."""

    assert models.churn_pipeline is not None
    assert models.clv_pipeline is not None


def test_actual_classifier(models: ModelRegistry) -> None:
    """Verify the selected classifier identity."""

    assert isinstance(
        models.churn_pipeline.named_steps["model"],
        LGBMClassifier,
    )


def test_actual_regressor(models: ModelRegistry) -> None:
    """Verify the selected regression estimator identity."""

    assert isinstance(
        models.clv_pipeline.named_steps["model"],
        ExtraTreesRegressor,
    )


def test_actual_churn_experiment(
    models: ModelRegistry,
) -> None:
    """Verify the exact selected churn experiment."""

    assert (
        models.metadata.churn_model.experiment_id
        == "eba34d01aebc441f937ec833131f505d"
    )


def test_actual_clv_experiment(
    models: ModelRegistry,
) -> None:
    """Verify the exact selected CLV experiment."""

    assert (
        models.metadata.clv_model.experiment_id
        == "31290876c6a74d0783d5a04a05d23cbb"
    )


def test_actual_metadata_contract(
    models: ModelRegistry,
) -> None:
    """Verify model metadata serialization."""

    metadata = models.get_metadata()

    restored = ModelMetadataResponse.model_validate_json(
        metadata.model_dump_json()
    )

    assert restored == metadata
    assert metadata.feature_count == 21
    assert tuple(metadata.feature_names) == MODEL_FEATURE_COLUMNS
    assert metadata.independent_test_evaluated is False


def test_actual_churn_metrics(
    models: ModelRegistry,
) -> None:
    """Verify recorded classifier validation metrics."""

    metrics = models.metadata.churn_model.metrics

    assert metrics.roc_auc == pytest.approx(
        0.8103114715952531
    )

    assert metrics.recall == pytest.approx(
        0.8418708240534521
    )

    assert models.churn_threshold == 0.5


def test_actual_clv_metrics(
    models: ModelRegistry,
) -> None:
    """Verify recorded regression validation metrics."""

    metrics = models.metadata.clv_model.metrics

    assert metrics.r2 == pytest.approx(
        0.6607334217953567
    )

    assert metrics.mae == pytest.approx(
        465.3278962285696
    )

    assert metrics.rmse == pytest.approx(
        2993.8306155647047
    )


@pytest.mark.parametrize(
    "attribute",
    ["churn_pipeline", "clv_pipeline"],
)
def test_actual_feature_alignment(
    models: ModelRegistry,
    attribute: str,
) -> None:
    """Verify raw and transformed feature alignment."""

    pipeline = getattr(models, attribute)

    preprocessing = pipeline.named_steps["preprocessing"]

    engagement = preprocessing.named_steps["engagement"]

    assert tuple(
        engagement.feature_names_in_
    ) == MODEL_FEATURE_COLUMNS

    assert engagement.n_features_in_ == 21

    assert pipeline.named_steps[
        "model"
    ].n_features_in_ == 60


def test_actual_churn_validation(
    models: ModelRegistry,
) -> None:
    """Validate the actual fitted classifier."""

    validate_churn_pipeline(models.churn_pipeline)


def test_actual_clv_validation(
    models: ModelRegistry,
) -> None:
    """Validate the actual fitted regressor."""

    validate_clv_pipeline(
        models.clv_pipeline,
        "ExtraTreesRegressor",
    )


def test_actual_churn_inference(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Verify valid classifier probability output."""

    probabilities = models.churn_pipeline.predict_proba(
        features
    )

    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_actual_clv_inference(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Verify valid regression output."""

    values = models.clv_pipeline.predict(features)

    assert values.shape == (1,)
    assert np.isfinite(values).all()


def test_churn_prediction_reproduction(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Reproduce the verified synthetic customer prediction."""

    probability = models.churn_pipeline.predict_proba(
        features
    )[0, 1]

    assert probability == pytest.approx(
        0.2594243806492785,
        abs=1e-8,
        rel=1e-8,
    )


def test_clv_prediction_reproduction(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Reproduce the verified synthetic CLV prediction."""

    value = models.clv_pipeline.predict(features)[0]

    assert value == pytest.approx(
        375.9426491810555,
        abs=1e-8,
        rel=1e-8,
    )


def test_churn_threshold(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Apply the selected threshold consistently."""

    probability = models.churn_pipeline.predict_proba(
        features
    )[0, 1]

    prediction = int(
        probability >= models.churn_threshold
    )

    assert prediction == 0


def test_batch_inference(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Verify both models accept multiple customer rows."""

    batch = pd.concat(
        [features] * 10,
        ignore_index=True,
    )

    probabilities = models.churn_pipeline.predict_proba(
        batch
    )

    values = models.clv_pipeline.predict(batch)

    assert probabilities.shape == (10, 2)
    assert values.shape == (10,)

    assert np.isfinite(probabilities).all()
    assert np.isfinite(values).all()

    assert np.allclose(
        probabilities,
        probabilities[0],
    )

    assert np.allclose(values, values[0])


def test_unknown_country(
    models: ModelRegistry,
    features: pd.DataFrame,
) -> None:
    """Verify fitted encoding handles unseen countries."""

    changed = features.copy()

    changed["country"] = "Synthetic Unseen Country"

    probabilities = models.churn_pipeline.predict_proba(
        changed
    )

    values = models.clv_pipeline.predict(changed)

    assert probabilities.shape == (1, 2)
    assert values.shape == (1,)

    assert np.isfinite(probabilities).all()
    assert np.isfinite(values).all()


@pytest.mark.parametrize(
    "attribute",
    ["churn_pipeline", "clv_pipeline"],
)
def test_engagement_reference_preserved(
    models: ModelRegistry,
    features: pd.DataFrame,
    attribute: str,
) -> None:
    """Ensure inference does not modify fitted training references."""

    pipeline = getattr(models, attribute)

    engagement = pipeline.named_steps[
        "preprocessing"
    ].named_steps["engagement"]

    reference = engagement.reference_.copy(deep=True)
    weights = dict(engagement.weights_)

    pipeline.predict(features)

    pd.testing.assert_frame_equal(
        engagement.reference_,
        reference,
    )

    assert engagement.weights_ == weights


@pytest.mark.parametrize(
    "attribute",
    ["churn_pipeline", "clv_pipeline"],
)
def test_engagement_recalculation(
    models: ModelRegistry,
    features: pd.DataFrame,
    attribute: str,
) -> None:
    """Verify engagement is recalculated from the fitted reference."""

    pipeline = getattr(models, attribute)

    changed = features.copy()

    changed["engagement_score"] = 0.0

    original = pipeline.predict(features)
    modified = pipeline.predict(changed)

    np.testing.assert_allclose(
        original,
        modified,
        rtol=1e-10,
        atol=1e-10,
    )


def test_actual_metadata_copy(
    models: ModelRegistry,
) -> None:
    """Verify external metadata copies cannot alter the registry."""

    metadata = models.get_metadata()

    metadata.churn_model.threshold = 0.8

    assert models.churn_threshold == 0.5