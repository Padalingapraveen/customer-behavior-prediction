"""Verify customer prediction REST API endpoints."""

from datetime import date
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.lifecycle import ApplicationResources
from api.main import create_app
from api.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
)
from api.services import (
    PredictionInferenceError,
    PredictionPersistenceError,
    PredictionResult,
)

import csv
from io import StringIO

from api.schemas.batch import BatchPredictionResponse
from api.settings import BatchSettings
@pytest.fixture

def payload() -> dict[str, Any]:
    """Return a valid synthetic customer request."""

    return {
        "customer_id": 12347,
        "prediction_date": "2011-09-01",
        "recency_days": 30,
        "frequency": 12,
        "monetary_total": 1500.0,
        "monetary_average": 125.0,
        "historical_clv": 1400.0,
        "average_basket_size": 8.0,
        "purchase_frequency_trend": 0.1,
        "purchase_gap_variance": 25.0,
        "return_rate": 0.02,
        "seasonal_concentration": 0.35,
        "discount_sensitivity": 0.15,
        "engagement_score": 70.0,
        "affinity_seasonal": 0.1,
        "affinity_toys_games": 0.1,
        "affinity_bags_accessories": 0.1,
        "affinity_kitchen_dining": 0.2,
        "affinity_garden_outdoor": 0.05,
        "affinity_home_decor": 0.25,
        "affinity_gifts_stationery": 0.1,
        "affinity_other": 0.1,
        "country": "United Kingdom",
    }


@pytest.fixture
def prediction_result() -> PredictionResult:
    """Return a controlled inference result."""

    return PredictionResult(
        customer_id=12347,
        prediction_date=date(2011, 9, 1),
        country="United Kingdom",
        prediction_horizon_days=90,
        churn_probability=0.75,
        churn_threshold=0.5,
        churn_class=1,
        predicted_clv=375.94,
        churn_model_name="lightgbm",
        churn_experiment_id="test_churn_experiment",
        clv_model_name="clv_regression",
        clv_experiment_id="test_clv_experiment",
    )


@pytest.fixture
def prediction_response(
    prediction_result: PredictionResult,
) -> PredictionResponse:
    """Return a controlled persisted prediction."""

    return PredictionResponse(
        prediction_id=1,
        **prediction_result.model_dump(
            exclude={"country"}
        ),
    )


@pytest.fixture
def resources(
    prediction_result: PredictionResult,
    prediction_response: PredictionResponse,
) -> ApplicationResources:
    """Provide mock application resources."""

    database = Mock()
    database.check_health.return_value = True

    registry = Mock()
    registry.churn_pipeline = Mock()
    registry.clv_pipeline = Mock()

    prediction_service = Mock()
    prediction_service.predict.return_value = (
        prediction_result
    )

    persistence_service = Mock()
    persistence_service.persist.return_value = (
        prediction_response
    )

    return ApplicationResources(
        settings=Mock(),
        database=database,
        registry=registry,
        prediction_service=prediction_service,
        persistence_service=persistence_service,
    )


@pytest.fixture
def app(
    resources: ApplicationResources,
) -> FastAPI:
    """Create an application with controlled resources."""

    application = create_app()
    application.state.resources = resources

    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    """Create a client without executing the real lifespan."""

    return TestClient(
        app,
        raise_server_exceptions=False,
    )


def test_application_factory() -> None:
    """Create independent application instances."""

    first = create_app()
    second = create_app()

    assert first is not second
    assert first.state is not second.state

    assert first.title == (
        "Customer Behavior Prediction Platform"
    )

    assert first.version == "1.0.0"
    assert first.debug is False


def test_openapi_routes(client: TestClient) -> None:
    """Verify the currently implemented API contract."""

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "get" in paths["/health"]
    assert "get" in paths["/models/metadata"]
    assert "post" in paths["/predict"]
    assert "post" in paths["/predict/batch"]

    assert "multipart/form-data" in (
        paths["/predict/batch"]["post"]
        ["requestBody"]["content"]
)
    


@pytest.mark.parametrize(
    "path",
    [
        "/docs",
        "/redoc",
        "/openapi.json",
    ],
)
def test_documentation(
    client: TestClient,
    path: str,
) -> None:
    """Expose built-in API documentation."""

    response = client.get(path)

    assert response.status_code == 200


def test_healthy_application(
    client: TestClient,
    resources: ApplicationResources,
) -> None:
    """Report healthy database and loaded models."""

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "database": "connected",
        "churn_model": "loaded",
        "clv_model": "loaded",
    }

    resources.database.check_health.assert_called_once()


@pytest.mark.parametrize(
    "database_ready,churn_ready,clv_ready",
    [
        (False, True, True),
        (True, False, True),
        (True, True, False),
        (False, False, True),
        (False, True, False),
        (True, False, False),
        (False, False, False),
    ],
)
def test_unhealthy_application(
    client: TestClient,
    resources: ApplicationResources,
    database_ready: bool,
    churn_ready: bool,
    clv_ready: bool,
) -> None:
    """Return HTTP 503 for unavailable components."""

    resources.database.check_health.return_value = (
        database_ready
    )

    resources.registry.churn_pipeline = (
        Mock() if churn_ready else None
    )

    resources.registry.clv_pipeline = (
        Mock() if clv_ready else None
    )

    response = client.get("/health")

    assert response.status_code == 503

    assert response.json() == {
        "status": "unhealthy",
        "database": (
            "connected"
            if database_ready
            else "unavailable"
        ),
        "churn_model": (
            "loaded"
            if churn_ready
            else "unavailable"
        ),
        "clv_model": (
            "loaded"
            if clv_ready
            else "unavailable"
        ),
    }


def test_health_without_resources(
    app: FastAPI,
    client: TestClient,
) -> None:
    """Report unavailable resources before initialization."""

    app.state.resources = None

    response = client.get("/health")

    assert response.status_code == 503

    assert response.json() == {
        "status": "unhealthy",
        "database": "unavailable",
        "churn_model": "unavailable",
        "clv_model": "unavailable",
    }


def test_health_rechecks_database(
    client: TestClient,
    resources: ApplicationResources,
) -> None:
    """Check current database connectivity on every request."""

    resources.database.check_health.side_effect = [
        True,
        False,
        True,
    ]

    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 503
    assert client.get("/health").status_code == 200

    assert resources.database.check_health.call_count == 3


def test_metadata_without_resources(
    app: FastAPI,
    client: TestClient,
) -> None:
    """Reject metadata requests without initialized resources."""

    app.state.resources = None

    response = client.get("/models/metadata")

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Application resources unavailable"
    }


def test_metadata_service_failure(
    client: TestClient,
    resources: ApplicationResources,
) -> None:
    """Prevent unexpected metadata errors from leaking."""

    resources.registry.get_metadata.side_effect = (
        RuntimeError("Internal metadata failure")
    )

    response = client.get("/models/metadata")

    assert response.status_code == 500
    assert "Internal metadata failure" not in response.text


def test_successful_prediction(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
    prediction_result: PredictionResult,
    prediction_response: PredictionResponse,
) -> None:
    """Generate, persist and return a validated prediction."""

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200

    assert response.json() == (
        prediction_response.model_dump(mode="json")
    )

    resources.prediction_service.predict.assert_called_once_with(
        PredictionRequest.model_validate(payload)
    )

    resources.persistence_service.persist.assert_called_once_with(
        prediction_result
    )


def test_inference_precedes_persistence(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
    prediction_result: PredictionResult,
    prediction_response: PredictionResponse,
) -> None:
    """Execute inference before database persistence."""

    execution_order = []

    def infer(
        request: PredictionRequest,
    ) -> PredictionResult:
        """Record inference execution."""

        execution_order.append("inference")

        assert request.customer_id == 12347

        return prediction_result

    def persist(
        result: PredictionResult,
    ) -> PredictionResponse:
        """Record persistence execution."""

        execution_order.append("persistence")

        assert result is prediction_result

        return prediction_response

    resources.prediction_service.predict.side_effect = infer
    resources.persistence_service.persist.side_effect = persist

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    assert execution_order == [
        "inference",
        "persistence",
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", 0),
        ("customer_id", "12347"),
        ("prediction_date", "invalid"),
        ("prediction_date", "2023-02-29"),
        ("frequency", 0),
        ("frequency", "12"),
        ("recency_days", -1),
        ("monetary_total", -10.0),
        ("engagement_score", 101.0),
        ("affinity_other", 1.1),
        ("country", ""),
    ],
)
def test_invalid_prediction(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
    field: str,
    value: object,
) -> None:
    """Reject invalid requests before invoking services."""

    payload[field] = value

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422

    resources.prediction_service.predict.assert_not_called()
    resources.persistence_service.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "customer_id",
        "prediction_date",
        "frequency",
        "country",
    ],
)
def test_missing_prediction_fields(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
    field: str,
) -> None:
    """Reject incomplete customer feature requests."""

    payload.pop(field)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    resources.prediction_service.predict.assert_not_called()
    resources.persistence_service.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    ],
)
def test_extra_target_fields(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
    field: str,
) -> None:
    """Reject future target information in model input."""

    payload[field] = 1

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    resources.prediction_service.predict.assert_not_called()
    resources.persistence_service.persist.assert_not_called()


def test_empty_prediction_request(
    client: TestClient,
    resources: ApplicationResources,
) -> None:
    """Reject an empty prediction request."""

    response = client.post("/predict", json={})

    assert response.status_code == 422

    resources.prediction_service.predict.assert_not_called()
    resources.persistence_service.persist.assert_not_called()


def test_malformed_json(
    client: TestClient,
    resources: ApplicationResources,
) -> None:
    """Reject malformed JSON request bodies."""

    response = client.post(
        "/predict",
        content='{"customer_id":',
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422

    resources.prediction_service.predict.assert_not_called()
    resources.persistence_service.persist.assert_not_called()


def test_inference_failure(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Return controlled errors without attempting persistence."""

    resources.prediction_service.predict.side_effect = (
        PredictionInferenceError(
            "Private model error details"
        )
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Unable to generate customer prediction"
    }

    assert "Private model error details" not in response.text

    resources.persistence_service.persist.assert_not_called()


def test_persistence_failure(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Return HTTP 503 when prediction persistence fails."""

    resources.persistence_service.persist.side_effect = (
        PredictionPersistenceError(
            "Private database error details"
        )
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Unable to persist customer prediction"
    }

    assert "Private database error details" not in response.text

    resources.prediction_service.predict.assert_called_once()
    resources.persistence_service.persist.assert_called_once()


def test_unexpected_inference_failure(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Prevent unexpected inference exceptions from leaking."""

    resources.prediction_service.predict.side_effect = (
        RuntimeError("Private internal error")
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 500
    assert "Private internal error" not in response.text

    resources.persistence_service.persist.assert_not_called()


def test_unexpected_persistence_failure(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Prevent unexpected persistence exceptions from leaking."""

    resources.persistence_service.persist.side_effect = (
        RuntimeError("Private persistence error")
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 500

    assert "Private persistence error" not in response.text


def test_prediction_without_resources(
    app: FastAPI,
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    """Reject predictions before resource initialization."""

    app.state.resources = None

    response = client.post("/predict", json=payload)

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Application resources unavailable"
    }


def test_invalid_service_response(
    client: TestClient,
    resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Reject malformed prediction responses."""

    resources.persistence_service.persist.return_value = {
        "prediction_id": 1,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 500


def test_unknown_route(client: TestClient) -> None:
    """Return HTTP 404 for an unsupported endpoint."""

    response = client.get("/unknown")

    assert response.status_code == 404


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/predict"),
        ("POST", "/health"),
        ("POST", "/models/metadata"),
    ],
)
def test_unsupported_methods(
    client: TestClient,
    method: str,
    path: str,
) -> None:
    """Return HTTP 405 for unsupported methods."""

    response = client.request(method, path)

    assert response.status_code == 405

@pytest.fixture
def batch_resources(
    resources: ApplicationResources,
    prediction_result: PredictionResult,
    prediction_response: PredictionResponse,
) -> ApplicationResources:
    """Configure controlled batch prediction resources."""

    resources.settings.api.batch = BatchSettings(
        max_rows=10000,
        max_upload_bytes=10485760,
    )

    resources.prediction_service.predict_batch.return_value = [
        prediction_result
    ]

    resources.persistence_service.persist_batch.return_value = [
        prediction_response
    ]

    return resources


def create_csv_content(
    payload: dict[str, Any],
) -> bytes:
    """Serialize a valid synthetic customer as CSV."""

    buffer = StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=list(payload),
    )

    writer.writeheader()
    writer.writerow(payload)

    return buffer.getvalue().encode("utf-8")


def test_successful_batch_prediction(
    client: TestClient,
    batch_resources: ApplicationResources,
    payload: dict[str, Any],
    prediction_result: PredictionResult,
    prediction_response: PredictionResponse,
) -> None:
    """Verify successful multipart CSV prediction."""

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                create_csv_content(payload),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200, response.text

    result = BatchPredictionResponse.model_validate_json(
        response.content
    )

    assert result.filename == "customers.csv"
    assert result.total_records == 1
    assert result.successful_predictions == 1

    assert result.predictions == [
        prediction_response
    ]

    batch_resources.prediction_service.predict_batch.assert_called_once_with(
        [PredictionRequest.model_validate(payload)]
    )

    batch_resources.persistence_service.persist_batch.assert_called_once_with(
        [prediction_result]
    )


@pytest.mark.parametrize(
    "filename,content",
    [
        ("customers.xlsx", b"invalid"),
        ("customers.csv", b""),
        ("customers.csv", b"customer_id\n12347"),
        ("customers.csv", b"\xff\xfe"),
    ],
)
def test_invalid_batch_upload(
    client: TestClient,
    batch_resources: ApplicationResources,
    filename: str,
    content: bytes,
) -> None:
    """Reject malformed uploads without invoking models."""

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                filename,
                content,
                "text/csv",
            )
        },
    )

    assert response.status_code == 422

    batch_resources.prediction_service.predict_batch.assert_not_called()
    batch_resources.persistence_service.persist_batch.assert_not_called()


def test_missing_batch_file(
    client: TestClient,
    batch_resources: ApplicationResources,
) -> None:
    """Reject requests without an uploaded file."""

    response = client.post("/predict/batch")

    assert response.status_code == 422

    batch_resources.prediction_service.predict_batch.assert_not_called()
    batch_resources.persistence_service.persist_batch.assert_not_called()


def test_batch_upload_size_limit(
    client: TestClient,
    batch_resources: ApplicationResources,
) -> None:
    """Reject an upload exceeding the configured byte limit."""

    batch_resources.settings.api.batch = BatchSettings(
        max_rows=100,
        max_upload_bytes=10,
    )

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                b"x" * 11,
                "text/csv",
            )
        },
    )

    assert response.status_code == 413

    batch_resources.prediction_service.predict_batch.assert_not_called()
    batch_resources.persistence_service.persist_batch.assert_not_called()


def test_batch_row_limit(
    client: TestClient,
    batch_resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Reject batches exceeding the configured row count."""

    batch_resources.settings.api.batch = BatchSettings(
        max_rows=1,
        max_upload_bytes=10485760,
    )

    buffer = StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=list(payload),
    )

    writer.writeheader()
    writer.writerow(payload)
    writer.writerow(payload)

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                buffer.getvalue().encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 413

    batch_resources.prediction_service.predict_batch.assert_not_called()
    batch_resources.persistence_service.persist_batch.assert_not_called()


def test_batch_inference_failure(
    client: TestClient,
    batch_resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Prevent persistence when batch inference fails."""

    batch_resources.prediction_service.predict_batch.side_effect = (
        PredictionInferenceError(
            "Private model failure"
        )
    )

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                create_csv_content(payload),
                "text/csv",
            )
        },
    )

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Unable to generate customer predictions"
    }

    assert "Private model failure" not in response.text

    batch_resources.persistence_service.persist_batch.assert_not_called()


def test_batch_persistence_failure(
    client: TestClient,
    batch_resources: ApplicationResources,
    payload: dict[str, Any],
) -> None:
    """Return a controlled error for database failure."""

    batch_resources.persistence_service.persist_batch.side_effect = (
        PredictionPersistenceError(
            "Private database failure"
        )
    )

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                create_csv_content(payload),
                "text/csv",
            )
        },
    )

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Unable to persist customer predictions"
    }

    assert "Private database failure" not in response.text


def test_batch_without_resources(
    app: FastAPI,
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    """Reject batch requests before resource initialization."""

    app.state.resources = None

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                create_csv_content(payload),
                "text/csv",
            )
        },
    )

    assert response.status_code == 503
