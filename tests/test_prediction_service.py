"""Unit tests for the customer prediction inference service."""

from datetime import date
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from api.model_registry import ModelRegistry
from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    PredictionRequest,
)
from api.services import prediction_service
from api.services.prediction_service import (
    PredictionInferenceError,
    PredictionResult,
    PredictionService,
    get_prediction_horizon,
    prepare_model_input,
    validate_churn_output,
    validate_clv_output,
)


@pytest.fixture
def customer() -> PredictionRequest:
    """Return a valid synthetic prediction request."""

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


@pytest.fixture
def registry() -> Mock:
    """Return controlled serving pipelines and metadata."""

    registry = Mock(spec=ModelRegistry)

    registry.churn_pipeline = Mock()
    registry.clv_pipeline = Mock()

    registry.churn_pipeline.predict_proba.return_value = (
        np.array([[0.25, 0.75]])
    )

    registry.clv_pipeline.predict.return_value = (
        np.array([500.0])
    )

    metadata = Mock()

    metadata.churn_model.threshold = 0.5
    metadata.churn_model.model_name = "lightgbm"
    metadata.churn_model.experiment_id = "churn-experiment"

    metadata.clv_model.model_name = "clv_regression"
    metadata.clv_model.experiment_id = "clv-experiment"

    registry.get_metadata.return_value = metadata

    return registry


@pytest.fixture
def service(
    registry: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> PredictionService:
    """Return a service with controlled configuration."""

    monkeypatch.setattr(
        prediction_service,
        "load_config",
        lambda: {
            "features": {
                "clv_window_days": 90,
            },
        },
    )

    return PredictionService(registry)


def test_prediction_horizon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept the configured 90-day horizon."""

    monkeypatch.setattr(
        prediction_service,
        "load_config",
        lambda: {
            "features": {
                "clv_window_days": 90,
            },
        },
    )

    assert get_prediction_horizon() == 90


@pytest.mark.parametrize(
    "horizon",
    [0, 30, 180, -90, 90.0, "90", True, None],
)
def test_invalid_horizon(
    monkeypatch: pytest.MonkeyPatch,
    horizon: object,
) -> None:
    """Reject incompatible prediction horizons."""

    monkeypatch.setattr(
        prediction_service,
        "load_config",
        lambda: {
            "features": {
                "clv_window_days": horizon,
            },
        },
    )

    with pytest.raises(
        ValueError,
        match="must be 90 days",
    ):
        get_prediction_horizon()


def test_prepare_model_input(
    customer: PredictionRequest,
) -> None:
    """Preserve the exact model input contract."""

    frame = prepare_model_input([customer])

    assert frame.shape == (1, 21)
    assert tuple(frame.columns) == MODEL_FEATURE_COLUMNS

    assert "customer_id" not in frame.columns
    assert "prediction_date" not in frame.columns

    assert frame.iloc[0].to_dict() == (
        customer.to_model_features()
    )


def test_empty_input() -> None:
    """Reject empty prediction requests."""

    with pytest.raises(
        ValueError,
        match="At least one",
    ):
        prepare_model_input([])


def test_invalid_request_type() -> None:
    """Reject objects outside the request contract."""

    with pytest.raises(
        TypeError,
        match="Expected PredictionRequest",
    ):
        prepare_model_input([{}])


def test_revalidate_request(
    customer: PredictionRequest,
) -> None:
    """Reject invalid values introduced without validation."""

    invalid = customer.model_copy(
        update={"frequency": 0}
    )

    with pytest.raises(ValidationError):
        prepare_model_input([invalid])


def test_batch_input_order(
    customer: PredictionRequest,
) -> None:
    """Preserve the supplied customer row order."""

    second = customer.model_copy(
        update={
            "customer_id": 12348,
            "recency_days": 100,
        }
    )

    frame = prepare_model_input(
        [customer, second]
    )

    assert frame.shape == (2, 21)
    assert frame["recency_days"].tolist() == [30, 100]


@pytest.mark.parametrize(
    "probability",
    [0.0, 0.25, 0.5, 0.75, 1.0],
)
def test_valid_churn_output(
    probability: float,
) -> None:
    """Accept valid binary class probabilities."""

    output = np.array(
        [[1.0 - probability, probability]]
    )

    result = validate_churn_output(output, 1)

    assert result.shape == (1,)
    assert result[0] == pytest.approx(probability)


@pytest.mark.parametrize(
    "output",
    [
        np.array([0.25, 0.75]),
        np.array([[0.25]]),
        np.array([[0.2, 0.3, 0.5]]),
        np.array([[0.25, 0.75], [0.5, 0.5]]),
        np.array([]),
        np.array(0.5),
    ],
)
def test_invalid_churn_shape(
    output: np.ndarray,
) -> None:
    """Reject unexpected classifier output dimensions."""

    with pytest.raises(
        PredictionInferenceError,
        match="shape",
    ):
        validate_churn_output(output, 1)


@pytest.mark.parametrize(
    "output",
    [
        [["0.25", "0.75"]],
        [[True, False]],
        [[None, None]],
        [[0.25j, 0.75j]],
    ],
)
def test_invalid_churn_dtype(
    output: object,
) -> None:
    """Reject nonnumerical or unsupported probabilities."""

    with pytest.raises(
        PredictionInferenceError,
        match="numerical",
    ):
        validate_churn_output(output, 1)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_churn_output(
    value: float,
) -> None:
    """Reject nonfinite classifier probabilities."""

    with pytest.raises(
        PredictionInferenceError,
        match="Nonfinite",
    ):
        validate_churn_output(
            [[value, 0.5]],
            1,
        )


@pytest.mark.parametrize(
    "output",
    [
        [[-0.1, 1.1]],
        [[1.1, -0.1]],
        [[0.2, 1.2]],
    ],
)
def test_churn_probability_range(
    output: list[list[float]],
) -> None:
    """Reject probabilities outside zero and one."""

    with pytest.raises(
        PredictionInferenceError,
        match="outside valid range",
    ):
        validate_churn_output(output, 1)


@pytest.mark.parametrize(
    "output",
    [
        [[0.2, 0.2]],
        [[0.8, 0.8]],
        [[0.0, 0.0]],
    ],
)
def test_probability_sum(
    output: list[list[float]],
) -> None:
    """Reject invalid binary probability distributions."""

    with pytest.raises(
        PredictionInferenceError,
        match="sum to one",
    ):
        validate_churn_output(output, 1)


@pytest.mark.parametrize(
    "value",
    [-500.0, 0.0, 500.0, 100000.0],
)
def test_valid_clv_output(
    value: float,
) -> None:
    """Preserve legitimate signed regression predictions."""

    result = validate_clv_output([value], 1)

    assert result.shape == (1,)
    assert result[0] == value


@pytest.mark.parametrize(
    "output",
    [
        [[500.0]],
        [500.0, 600.0],
        [],
        500.0,
    ],
)
def test_invalid_clv_shape(
    output: object,
) -> None:
    """Reject incorrect regression output dimensions."""

    with pytest.raises(
        PredictionInferenceError,
        match="shape",
    ):
        validate_clv_output(output, 1)


@pytest.mark.parametrize(
    "output",
    [
        ["500"],
        [True],
        [None],
        [1j],
    ],
)
def test_invalid_clv_dtype(
    output: object,
) -> None:
    """Reject unsupported regression output types."""

    with pytest.raises(
        PredictionInferenceError,
        match="numerical",
    ):
        validate_clv_output(output, 1)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_clv(
    value: float,
) -> None:
    """Reject nonfinite regression predictions."""

    with pytest.raises(
        PredictionInferenceError,
        match="Nonfinite",
    ):
        validate_clv_output([value], 1)


def test_single_prediction(
    service: PredictionService,
    customer: PredictionRequest,
    registry: Mock,
) -> None:
    """Generate a valid unpersisted customer prediction."""

    result = service.predict(customer)

    assert isinstance(result, PredictionResult)

    assert result.customer_id == customer.customer_id
    assert result.prediction_date == customer.prediction_date
    assert result.country == customer.country

    assert result.prediction_horizon_days == 90
    assert result.churn_probability == 0.75
    assert result.churn_threshold == 0.5
    assert result.churn_class == 1
    assert result.predicted_clv == 500.0

    assert result.churn_model_name == "lightgbm"
    assert result.churn_experiment_id == "churn-experiment"
    assert result.clv_model_name == "clv_regression"
    assert result.clv_experiment_id == "clv-experiment"

    assert "prediction_id" not in result.model_dump()

    registry.churn_pipeline.predict_proba.assert_called_once()
    registry.clv_pipeline.predict.assert_called_once()


@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.0, 0),
        (0.4999, 0),
        (0.5, 1),
        (0.5001, 1),
        (1.0, 1),
    ],
)
def test_threshold_boundary(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
    probability: float,
    expected: int,
) -> None:
    """Apply the exact classification boundary."""

    registry.churn_pipeline.predict_proba.return_value = (
        np.array([[1.0 - probability, probability]])
    )

    result = service.predict(customer)

    assert result.churn_class == expected


def test_metadata_threshold(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
) -> None:
    """Use registry metadata instead of a hardcoded threshold."""

    registry.get_metadata.return_value.churn_model.threshold = 0.8

    result = service.predict(customer)

    assert result.churn_threshold == 0.8
    assert result.churn_class == 0


def test_negative_clv_prediction(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
) -> None:
    """Preserve negative predicted customer value."""

    registry.clv_pipeline.predict.return_value = (
        np.array([-100.0])
    )

    result = service.predict(customer)

    assert result.predicted_clv == -100.0


def test_vectorized_batch(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
) -> None:
    """Score multiple customers in one call per model."""

    requests = [
        customer.model_copy(
            update={"customer_id": customer_id}
        )
        for customer_id in [12347, 12348, 12349]
    ]

    registry.churn_pipeline.predict_proba.return_value = (
        np.array([
            [0.8, 0.2],
            [0.5, 0.5],
            [0.1, 0.9],
        ])
    )

    registry.clv_pipeline.predict.return_value = (
        np.array([100.0, 200.0, -50.0])
    )

    results = service.predict_batch(requests)

    assert len(results) == 3

    assert [
        result.customer_id for result in results
    ] == [12347, 12348, 12349]

    assert [
        result.churn_class for result in results
    ] == [0, 1, 1]

    assert [
        result.predicted_clv for result in results
    ] == [100.0, 200.0, -50.0]

    registry.churn_pipeline.predict_proba.assert_called_once()
    registry.clv_pipeline.predict.assert_called_once()

    frame = (
        registry.churn_pipeline.predict_proba.call_args.args[0]
    )

    assert frame.shape == (3, 21)


def test_empty_batch(
    service: PredictionService,
    registry: Mock,
) -> None:
    """Reject empty batches before executing either model."""

    with pytest.raises(ValueError):
        service.predict_batch([])

    registry.churn_pipeline.predict_proba.assert_not_called()
    registry.clv_pipeline.predict.assert_not_called()


def test_invalid_classifier_output(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
) -> None:
    """Stop inference when classifier output is invalid."""

    registry.churn_pipeline.predict_proba.return_value = (
        np.array([[np.nan, np.nan]])
    )

    with pytest.raises(
        PredictionInferenceError,
        match="Nonfinite churn",
    ):
        service.predict(customer)

    registry.clv_pipeline.predict.assert_not_called()


def test_invalid_regressor_output(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
) -> None:
    """Reject invalid CLV output without returning partial results."""

    registry.clv_pipeline.predict.return_value = (
        np.array([np.inf])
    )

    with pytest.raises(
        PredictionInferenceError,
        match="Nonfinite CLV",
    ):
        service.predict(customer)


@pytest.mark.parametrize(
    "pipeline,method",
    [
        ("churn_pipeline", "predict_proba"),
        ("clv_pipeline", "predict"),
    ],
)
def test_model_execution_failure(
    service: PredictionService,
    registry: Mock,
    customer: PredictionRequest,
    pipeline: str,
    method: str,
) -> None:
    """Convert model execution failures into service errors."""

    estimator = getattr(registry, pipeline)

    getattr(estimator, method).side_effect = RuntimeError(
        "Synthetic execution failure"
    )

    with pytest.raises(
        PredictionInferenceError,
        match="Unable to generate",
    ) as error:
        service.predict(customer)

    assert isinstance(
        error.value.__cause__,
        RuntimeError,
    )


def test_inconsistent_result(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Reject inconsistent intermediate classification results."""

    result = service.predict(customer)

    values = result.model_dump()
    values["churn_class"] = 0

    with pytest.raises(
        ValidationError,
        match="inconsistent",
    ):
        PredictionResult(**values)


def test_result_immutable(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Prevent accidental changes to validated predictions."""

    result = service.predict(customer)

    with pytest.raises(ValidationError):
        result.churn_class = 0


def test_result_serialization(
    service: PredictionService,
    customer: PredictionRequest,
) -> None:
    """Verify intermediate prediction serialization."""

    result = service.predict(customer)

    restored = PredictionResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_success_logging(
    service: PredictionService,
    customer: PredictionRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify structured inference execution logging."""

    with caplog.at_level("INFO"):
        service.predict(customer)

    assert "Prediction inference started" in caplog.text
    assert "Prediction inference completed" in caplog.text
    assert "records=1" in caplog.text
    assert "duration_ms=" in caplog.text