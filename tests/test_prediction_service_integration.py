"""Integration tests for actual customer prediction inference."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api.model_registry import (
    ModelRegistry,
    load_model_registry,
)
from api.schemas.prediction import PredictionRequest
from api.services.prediction_service import (
    PredictionService,
    prepare_model_input,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.utils.config import get_project_path, load_config


@pytest.fixture(scope="module")
def artifact_root() -> Path:
    """Return the configured model artifact directory."""

    config = load_config()

    return get_project_path(
        config["paths"]["model_artifacts"]
    )


@pytest.fixture(scope="module")
def registry(
    artifact_root: Path,
) -> ModelRegistry:
    """Load actual models and protect all existing artifacts."""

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

        current_paths = {
            path.resolve()
            for path in artifact_root.rglob("*")
            if path.is_file()
        }

        assert current_paths == {
            path.resolve()
            for path in paths
        }


@pytest.fixture(scope="module")
def service(
    registry: ModelRegistry,
) -> PredictionService:
    """Initialize the actual inference service."""

    return PredictionService(registry)


@pytest.fixture
def customer() -> PredictionRequest:
    """Return the previously verified synthetic customer."""

    return PredictionRequest(
        customer_id=12347,
        prediction_date=date(2011, 9, 1),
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


def test_actual_single_prediction(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify the complete single prediction service."""

    result = service.predict(customer)

    assert result.customer_id == customer.customer_id
    assert result.prediction_date == customer.prediction_date
    assert result.country == customer.country

    assert result.prediction_horizon_days == 90

    assert 0.0 <= result.churn_probability <= 1.0
    assert result.churn_threshold == 0.5
    assert result.churn_class in (0, 1)

    assert np.isfinite(result.predicted_clv)


def test_churn_reproduction(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Reproduce the previously verified churn probability."""

    result = service.predict(customer)

    assert result.churn_probability == pytest.approx(
        0.2594243806492785,
        rel=1e-8,
        abs=1e-8,
    )

    assert result.churn_class == 0


def test_clv_reproduction(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Reproduce the previously verified CLV prediction."""

    result = service.predict(customer)

    assert result.predicted_clv == pytest.approx(
        375.9426491810555,
        rel=1e-8,
        abs=1e-8,
    )


def test_actual_model_provenance(
    service: PredictionService,
    registry: ModelRegistry,
    customer: PredictionRequest,
) -> None:
    """Verify model provenance is copied from registry metadata."""

    result = service.predict(customer)

    metadata = registry.get_metadata()

    assert (
        result.churn_model_name
        == metadata.churn_model.model_name
    )

    assert (
        result.churn_experiment_id
        == metadata.churn_model.experiment_id
    )

    assert (
        result.clv_model_name
        == metadata.clv_model.model_name
    )

    assert (
        result.clv_experiment_id
        == metadata.clv_model.experiment_id
    )


def test_direct_pipeline_equivalence(
    service: PredictionService,
    registry: ModelRegistry,
    customer: PredictionRequest,
) -> None:
    """Verify service predictions match direct model execution."""

    features = prepare_model_input([customer])

    expected_probability = (
        registry.churn_pipeline.predict_proba(features)[0, 1]
    )

    expected_clv = (
        registry.clv_pipeline.predict(features)[0]
    )

    result = service.predict(customer)

    assert result.churn_probability == pytest.approx(
        expected_probability
    )

    assert result.predicted_clv == pytest.approx(
        expected_clv
    )


@pytest.mark.parametrize(
    "batch_size",
    [1, 5, 10, 50, 100],
)
def test_actual_batch(
    service: PredictionService,
    customer: PredictionRequest,
    batch_size: int,
) -> None:
    """Verify actual model batch inference."""

    requests = [
        customer.model_copy(
            update={
                "customer_id": 20000 + index,
            }
        )
        for index in range(batch_size)
    ]

    results = service.predict_batch(requests)

    assert len(results) == batch_size

    assert [
        result.customer_id for result in results
    ] == [
        request.customer_id for request in requests
    ]

    for result in results:
        assert np.isfinite(result.churn_probability)
        assert np.isfinite(result.predicted_clv)

        assert result.churn_probability == pytest.approx(
            0.2594243806492785
        )

        assert result.predicted_clv == pytest.approx(
            375.9426491810555
        )


def test_single_batch_equivalence(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify single and vectorized predictions agree."""

    requests = [
        customer.model_copy(
            update={
                "customer_id": 20000 + index,
                "recency_days": recency,
            }
        )
        for index, recency in enumerate(
            [5, 30, 90, 180, 365]
        )
    ]

    batch = service.predict_batch(requests)

    individual = [
        service.predict(request)
        for request in requests
    ]

    for single, grouped in zip(individual, batch):

        assert single.customer_id == grouped.customer_id

        assert single.churn_probability == pytest.approx(
            grouped.churn_probability,
            rel=1e-8,
            abs=1e-8,
        )

        assert single.predicted_clv == pytest.approx(
            grouped.predicted_clv,
            rel=1e-8,
            abs=1e-8,
        )

        assert single.churn_class == grouped.churn_class


def test_unknown_country(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify unseen countries are handled by fitted encoding."""

    changed = customer.model_copy(
        update={"country": "Synthetic Unseen Country"}
    )

    result = service.predict(changed)

    assert result.country == "Synthetic Unseen Country"
    assert np.isfinite(result.churn_probability)
    assert np.isfinite(result.predicted_clv)


def test_engagement_recalculation(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify fitted preprocessing recalculates engagement."""

    changed = customer.model_copy(
        update={"engagement_score": 0.0}
    )

    original = service.predict(customer)
    modified = service.predict(changed)

    assert original.churn_probability == pytest.approx(
        modified.churn_probability
    )

    assert original.predicted_clv == pytest.approx(
        modified.predicted_clv
    )


@pytest.mark.parametrize(
    "attribute",
    ["churn_pipeline", "clv_pipeline"],
)
def test_training_reference_preserved(
    service: PredictionService,
    registry: ModelRegistry,
    customer: PredictionRequest,
    attribute: str,
) -> None:
    """Verify inference preserves fitted engagement references."""

    pipeline = getattr(registry, attribute)

    engagement = pipeline.named_steps[
        "preprocessing"
    ].named_steps["engagement"]

    reference = engagement.reference_.copy(deep=True)
    weights = dict(engagement.weights_)

    service.predict(customer)

    pd.testing.assert_frame_equal(
        engagement.reference_,
        reference,
    )

    assert engagement.weights_ == weights


def test_request_preserved(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify inference does not modify the supplied request."""

    original = customer.model_dump()

    service.predict(customer)

    assert customer.model_dump() == original


def test_repeated_inference(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify repeated inference is deterministic."""

    first = service.predict(customer)
    second = service.predict(customer)

    assert first == second


def test_metadata_preserved(
    service: PredictionService,
    registry: ModelRegistry,
    customer: PredictionRequest,
) -> None:
    """Verify inference does not modify registry metadata."""

    original = registry.get_metadata()

    service.predict(customer)

    assert registry.get_metadata() == original