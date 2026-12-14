"""End-to-end integration tests for the customer prediction API."""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Barrier
from typing import Any, Iterator
from uuid import uuid4
from time import perf_counter
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.schema import CreateSchema, DropSchema

from api import lifecycle
from api.database import Base, DatabaseManager, create_database_manager
from api.main import create_app
from api.models import Customer, Prediction
from api.schemas.metadata import ModelMetadataResponse
from api.schemas.prediction import PredictionResponse
from api.services import persistence_service
from api.services.prediction_service import PredictionResult
from api.settings import BackendSettings, load_backend_settings
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.utils.config import get_project_path, load_config
import csv
from io import StringIO
from statistics import mean, median, quantiles
from api.schemas.batch import BatchPredictionResponse
from httpx import Response

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_INTEGRATION") != "1",
    reason="Explicit PostgreSQL integration opt-in required",
)


def get_public_counts(
    database: DatabaseManager,
) -> dict[str, int]:
    """Read permanent application table counts."""

    tables = (
        "customers",
        "transactions",
        "predictions",
        "segments",
    )

    with database.session() as session:
        return {
            table: session.execute(
                text(f"SELECT COUNT(*) FROM public.{table}")
            ).scalar_one()
            for table in tables
        }


def get_counts(
    database: DatabaseManager,
) -> tuple[int, int]:
    """Read customer and prediction counts in the test schema."""

    with database.session() as session:
        customers = session.execute(
            select(func.count()).select_from(Customer)
        ).scalar_one()

        predictions = session.execute(
            select(func.count()).select_from(Prediction)
        ).scalar_one()

    return customers, predictions


@pytest.fixture(scope="module", autouse=True)
def protect_artifacts() -> Iterator[None]:
    """Ensure integration testing does not modify model artifacts."""

    config = load_config()

    root: Path = get_project_path(
        config["paths"]["model_artifacts"]
    )

    paths = sorted(
        path.resolve()
        for path in root.rglob("*")
        if path.is_file()
    )

    assert paths

    protected = calculate_file_hashes(paths)

    try:
        yield
    finally:
        verify_file_integrity(protected)

        current = {
            path.resolve()
            for path in root.rglob("*")
            if path.is_file()
        }

        assert current == set(paths)


@pytest.fixture
def database() -> Iterator[DatabaseManager]:
    """Create an isolated PostgreSQL schema for each test."""

    settings = load_backend_settings()

    assert settings.credentials.host in {
        "127.0.0.1",
        "localhost",
    }

    assert (
        settings.credentials.database
        == "customer_behavior"
    )

    manager = create_database_manager(settings)

    schema = f"test_api_{uuid4().hex}"

    schema_created = False

    try:
        assert manager.check_health()

        baseline = get_public_counts(manager)

        with manager.engine.begin() as connection:
            connection.execute(CreateSchema(schema))

        schema_created = True

        manager.engine.update_execution_options(
            schema_translate_map={None: schema}
        )

        with manager.engine.begin() as connection:
            Base.metadata.create_all(
                connection,
                tables=[
                    Customer.__table__,
                    Prediction.__table__,
                ],
            )

        assert get_counts(manager) == (0, 0)

        yield manager

    finally:
        try:
            if schema_created:
                with manager.engine.begin() as connection:
                    connection.execute(
                        DropSchema(schema, cascade=True)
                    )

                assert get_public_counts(manager) == baseline

                with manager.session() as session:
                    exists = session.execute(
                        text(
                            """
                            SELECT EXISTS (
                                SELECT 1
                                FROM information_schema.schemata
                                WHERE schema_name = :schema
                            )
                            """
                        ),
                        {"schema": schema},
                    ).scalar_one()

                    assert exists is False

        finally:
            manager.dispose()


@pytest.fixture
def client(
    database: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """Run the actual API using the isolated database manager."""

    def create_isolated_manager(
        settings: BackendSettings,
    ) -> DatabaseManager:
        """Return the preconfigured test database manager."""

        assert settings.credentials.database == "customer_behavior"

        return database

    monkeypatch.setattr(
        lifecycle,
        "create_database_manager",
        create_isolated_manager,
    )

    app = create_app()

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as test_client:

        assert app.state.resources is not None

        assert app.state.resources.database is database

        assert (
            database.engine.get_execution_options()
            ["schema_translate_map"][None]
            .startswith("test_api_")
        )

        yield test_client

    assert app.state.resources is None


@pytest.fixture
def payload() -> dict[str, Any]:
    """Return the previously verified synthetic customer features."""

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
        "affinity_seasonal": 0.10,
        "affinity_toys_games": 0.10,
        "affinity_bags_accessories": 0.10,
        "affinity_kitchen_dining": 0.20,
        "affinity_garden_outdoor": 0.05,
        "affinity_home_decor": 0.25,
        "affinity_gifts_stationery": 0.10,
        "affinity_other": 0.10,
        "country": "United Kingdom",
    }


def test_actual_health(
    client: TestClient,
) -> None:
    """Verify actual application readiness."""

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "database": "connected",
        "churn_model": "loaded",
        "clv_model": "loaded",
    }


def test_actual_metadata(
    client: TestClient,
) -> None:
    """Verify metadata from the actual serving registry."""

    response = client.get("/models/metadata")

    assert response.status_code == 200

    metadata = ModelMetadataResponse.model_validate_json(
        response.content
    )

    assert metadata.feature_count == 21

    assert metadata.churn_model.model_name == "lightgbm"

    assert (
        metadata.clv_model.algorithm
        == "ExtraTreesRegressor"
    )

    assert metadata.independent_test_evaluated is False

    assert metadata.churn_model.selection_status == "provisional"

    assert metadata.clv_model.selection_status == "provisional"


def test_actual_prediction(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify real model inference and committed persistence."""

    response = client.post("/predict", json=payload)

    assert response.status_code == 200, response.text

    result = PredictionResponse.model_validate_json(
        response.content
    )

    assert result.prediction_id > 0
    assert result.customer_id == 12347
    assert result.prediction_date == date(2011, 9, 1)
    assert result.prediction_horizon_days == 90

    assert result.churn_probability == pytest.approx(
        0.2594243806492785,
        rel=1e-8,
        abs=1e-8,
    )

    assert result.predicted_clv == pytest.approx(
        375.9426491810555,
        rel=1e-8,
        abs=1e-8,
    )

    assert result.churn_threshold == 0.5
    assert result.churn_class == 0

    assert get_counts(database) == (1, 1)


def test_database_response_consistency(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Compare every persisted prediction field with the response."""

    response = client.post("/predict", json=payload)

    assert response.status_code == 200, response.text

    result = PredictionResponse.model_validate_json(
        response.content
    )

    with database.session() as session:
        record = session.get(
            Prediction,
            result.prediction_id,
        )

        customer = session.get(
            Customer,
            result.customer_id,
        )

        assert record is not None
        assert customer is not None

        assert customer.country == payload["country"]

        for field, value in result.model_dump().items():

            if field == "predicted_clv":
                assert record.predicted_clv == Decimal(
                    str(value)
                )
            else:
                assert getattr(record, field) == value

        assert record.created_at is not None


def test_prediction_history(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Preserve repeated predictions for the same customer."""

    first = client.post("/predict", json=payload)
    second = client.post("/predict", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["prediction_id"]
        != second.json()["prediction_id"]
    )

    assert get_counts(database) == (1, 2)


def test_multiple_customers(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Persist independent customer predictions."""

    for customer_id in [12347, 12348, 12349]:

        changed = {
            **payload,
            "customer_id": customer_id,
        }

        response = client.post(
            "/predict",
            json=changed,
        )

        assert response.status_code == 200

        assert response.json()["customer_id"] == customer_id

    assert get_counts(database) == (3, 3)


def test_existing_country_preserved(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Preserve existing customer country during new predictions."""

    first = client.post("/predict", json=payload)

    assert first.status_code == 200

    changed = {
        **payload,
        "country": "France",
    }

    second = client.post("/predict", json=changed)

    assert second.status_code == 200

    with database.session() as session:
        customer = session.get(
            Customer,
            payload["customer_id"],
        )

        assert customer is not None
        assert customer.country == "United Kingdom"

    assert get_counts(database) == (1, 2)


def test_unknown_country(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify inference accepts unseen country categories."""

    payload["country"] = "Synthetic Unseen Country"

    response = client.post("/predict", json=payload)

    assert response.status_code == 200, response.text

    result = PredictionResponse.model_validate_json(
        response.content
    )

    assert 0.0 <= result.churn_probability <= 1.0

    assert get_counts(database) == (1, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", 0),
        ("customer_id", "12347"),
        ("prediction_date", "invalid"),
        ("prediction_date", "2023-02-29"),
        ("frequency", 0),
        ("recency_days", -1),
        ("monetary_total", -100.0),
        ("engagement_score", 101.0),
        ("affinity_other", 1.5),
        ("country", ""),
    ],
)
def test_invalid_requests_no_writes(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    field: str,
    value: object,
) -> None:
    """Reject invalid HTTP requests without database writes."""

    payload[field] = value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    assert get_counts(database) == (0, 0)


@pytest.mark.parametrize(
    "field",
    [
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    ],
)
def test_target_leakage_rejected(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    field: str,
) -> None:
    """Reject target information before inference and persistence."""

    payload[field] = 1

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

    assert get_counts(database) == (0, 0)


def test_actual_transaction_rollback(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Force a database constraint failure and verify rollback."""

    original_builder = (
        persistence_service.build_prediction_record
    )

    def invalid_record(
        result: PredictionResult,
    ) -> Prediction:
        """Create an invalid ORM record for rollback testing."""

        record = original_builder(result)

        record.churn_probability = 1.5

        return record

    monkeypatch.setattr(
        persistence_service,
        "build_prediction_record",
        invalid_record,
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Unable to persist customer prediction"
    }

    assert get_counts(database) == (0, 0)


def test_recovery_after_rollback(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify successful predictions after a failed transaction."""

    original_builder = (
        persistence_service.build_prediction_record
    )

    def invalid_record(
        result: PredictionResult,
    ) -> Prediction:
        """Create a prediction violating the binary class constraint."""

        record = original_builder(result)

        record.churn_class = 5

        return record

    with monkeypatch.context() as patch:

        patch.setattr(
            persistence_service,
            "build_prediction_record",
            invalid_record,
        )

        failed = client.post("/predict", json=payload)

        assert failed.status_code == 503

        assert get_counts(database) == (0, 0)

    recovered = client.post("/predict", json=payload)

    assert recovered.status_code == 200

    assert get_counts(database) == (1, 1)


def test_concurrent_predictions(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify concurrent inference and customer insertion."""

    workers = 4

    barrier = Barrier(workers, timeout=30)

    def predict_customer(index: int) -> int:
        """Execute one concurrent HTTP prediction."""

        barrier.wait()

        response = client.post(
            "/predict",
            json=payload,
        )

        assert response.status_code == 200, (
            f"Worker {index}: {response.text}"
        )

        result = PredictionResponse.model_validate_json(
            response.content
        )

        assert result.churn_probability == pytest.approx(
            0.2594243806492785,
            rel=1e-8,
            abs=1e-8,
        )

        assert result.predicted_clv == pytest.approx(
            375.9426491810555,
            rel=1e-8,
            abs=1e-8,
        )

        return result.prediction_id

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        identifiers = list(
            executor.map(
                predict_customer,
                range(workers),
            )
        )

    assert len(set(identifiers)) == workers

    assert get_counts(database) == (1, workers)


def test_connection_pool_recovery(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Ensure HTTP predictions release database connections."""

    pool = database.engine.pool

    baseline = pool.checkedout()

    for _ in range(3):

        response = client.post("/predict", json=payload)

        assert response.status_code == 200

    assert pool.checkedout() == baseline

    assert get_counts(database) == (1, 3)


def test_public_tables_preserved(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Ensure API test writes never reach permanent tables."""

    before = get_public_counts(database)

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    assert get_counts(database) == (1, 1)

    after = get_public_counts(database)

    assert after == before

def build_batch_csv(
    records: list[dict[str, Any]],
) -> bytes:
    """Serialize customer feature records into CSV bytes."""

    buffer = StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=list(records[0]),
    )

    writer.writeheader()
    writer.writerows(records)

    return buffer.getvalue().encode("utf-8")


def upload_batch(
    client: TestClient,
    records: list[dict[str, Any]],
) -> Response:
    """Submit customer records through the multipart endpoint."""

    return client.post(
        "/predict/batch",
        files={
            "file": (
                "customers.csv",
                build_batch_csv(records),
                "text/csv",
            )
        },
    )


def test_actual_single_record_batch(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify real inference and persistence for one CSV record."""

    response = upload_batch(
        client,
        [payload],
    )

    assert response.status_code == 200, response.text

    result = BatchPredictionResponse.model_validate_json(
        response.content
    )

    assert result.filename == "customers.csv"
    assert result.total_records == 1
    assert result.successful_predictions == 1

    prediction = result.predictions[0]

    assert prediction.customer_id == payload["customer_id"]
    assert prediction.prediction_id > 0

    assert prediction.churn_probability == pytest.approx(
        0.2594243806492785,
        rel=1e-8,
        abs=1e-8,
    )

    assert prediction.predicted_clv == pytest.approx(
        375.9426491810555,
        rel=1e-8,
        abs=1e-8,
    )

    assert get_counts(database) == (1, 1)


def test_actual_multiple_record_batch(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify multiple customer predictions and input ordering."""

    customer_ids = [
        12349,
        12347,
        12348,
    ]

    records = [
        {
            **payload,
            "customer_id": customer_id,
        }
        for customer_id in customer_ids
    ]

    response = upload_batch(client, records)

    assert response.status_code == 200, response.text

    result = BatchPredictionResponse.model_validate_json(
        response.content
    )

    assert result.total_records == 3
    assert result.successful_predictions == 3

    assert [
        prediction.customer_id
        for prediction in result.predictions
    ] == customer_ids

    assert len({
        prediction.prediction_id
        for prediction in result.predictions
    }) == 3

    assert get_counts(database) == (3, 3)


def test_actual_batch_database_consistency(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Compare every returned prediction with persisted data."""

    records = [
        {
            **payload,
            "customer_id": customer_id,
        }
        for customer_id in [12347, 12348, 12349]
    ]

    response = upload_batch(client, records)

    assert response.status_code == 200, response.text

    result = BatchPredictionResponse.model_validate_json(
        response.content
    )

    with database.session() as session:

        for prediction in result.predictions:

            stored = session.get(
                Prediction,
                prediction.prediction_id,
            )

            customer = session.get(
                Customer,
                prediction.customer_id,
            )

            assert stored is not None
            assert customer is not None

            assert customer.country == payload["country"]

            for field, value in prediction.model_dump().items():

                if field == "predicted_clv":
                    assert stored.predicted_clv == Decimal(
                        str(value)
                    )
                else:
                    assert getattr(stored, field) == value

            assert stored.created_at is not None

    assert get_counts(database) == (3, 3)


def test_actual_batch_single_prediction_equivalence(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Compare vectorized batch inference with single inference."""

    records = [
        payload,
        {
            **payload,
            "customer_id": 12348,
            "recency_days": 60,
        },
        {
            **payload,
            "customer_id": 12349,
            "frequency": 8,
        },
    ]

    batch_response = upload_batch(
        client,
        records,
    )

    assert batch_response.status_code == 200

    batch_result = BatchPredictionResponse.model_validate_json(
        batch_response.content
    )

    for record, batch_prediction in zip(
        records,
        batch_result.predictions,
    ):

        single_response = client.post(
            "/predict",
            json=record,
        )

        assert single_response.status_code == 200

        single_prediction = PredictionResponse.model_validate_json(
            single_response.content
        )

        assert batch_prediction.customer_id == (
            single_prediction.customer_id
        )

        assert batch_prediction.churn_probability == pytest.approx(
            single_prediction.churn_probability,
            rel=1e-8,
            abs=1e-8,
        )

        assert batch_prediction.predicted_clv == pytest.approx(
            single_prediction.predicted_clv,
            rel=1e-8,
            abs=1e-8,
        )

        assert batch_prediction.churn_class == (
            single_prediction.churn_class
        )

        assert batch_prediction.churn_threshold == (
            single_prediction.churn_threshold
        )

        assert batch_prediction.prediction_id != (
            single_prediction.prediction_id
        )

    assert get_counts(database) == (3, 6)


def test_actual_batch_duplicate_customers(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Preserve multiple predictions for one customer."""

    records = [
        payload,
        {
            **payload,
            "country": "France",
        },
        payload,
    ]

    response = upload_batch(client, records)

    assert response.status_code == 200

    result = BatchPredictionResponse.model_validate_json(
        response.content
    )

    assert result.total_records == 3

    assert len({
        prediction.prediction_id
        for prediction in result.predictions
    }) == 3

    assert get_counts(database) == (1, 3)

    with database.session() as session:

        customer = session.get(
            Customer,
            payload["customer_id"],
        )

        assert customer is not None
        assert customer.country == payload["country"]


def test_actual_batch_invalid_record_no_writes(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Reject an entire CSV when any customer record is invalid."""

    records = [
        payload,
        {
            **payload,
            "customer_id": 12348,
            "frequency": 0,
        },
    ]

    response = upload_batch(client, records)

    assert response.status_code == 422

    assert get_counts(database) == (0, 0)


def test_actual_batch_transaction_rollback(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roll back all batch writes after a database constraint error."""

    original_builder = (
        persistence_service.build_prediction_record
    )

    def invalid_record(
        result: PredictionResult,
    ) -> Prediction:
        """Force a constraint failure for the second customer."""

        record = original_builder(result)

        if result.customer_id == 12348:
            record.churn_probability = 1.5

        return record

    monkeypatch.setattr(
        persistence_service,
        "build_prediction_record",
        invalid_record,
    )

    records = [
        payload,
        {
            **payload,
            "customer_id": 12348,
        },
    ]

    response = upload_batch(client, records)

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Unable to persist customer predictions"
    }

    assert get_counts(database) == (0, 0)


def test_actual_batch_recovery_after_rollback(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that the API remains usable after batch rollback."""

    original_builder = (
        persistence_service.build_prediction_record
    )

    def invalid_record(
        result: PredictionResult,
    ) -> Prediction:
        """Force a database constraint violation."""

        record = original_builder(result)

        record.churn_class = 5

        return record

    records = [
        payload,
        {
            **payload,
            "customer_id": 12348,
        },
    ]

    with monkeypatch.context() as patch:

        patch.setattr(
            persistence_service,
            "build_prediction_record",
            invalid_record,
        )

        failed = upload_batch(client, records)

        assert failed.status_code == 503

    assert get_counts(database) == (0, 0)

    recovered = upload_batch(client, records)

    assert recovered.status_code == 200

    assert get_counts(database) == (2, 2)


def test_actual_batch_connection_pool_recovery(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify batch requests release database connections."""

    pool = database.engine.pool

    baseline = pool.checkedout()

    records = [
        payload,
        {
            **payload,
            "customer_id": 12348,
        },
    ]

    for _ in range(3):

        response = upload_batch(client, records)

        assert response.status_code == 200

        assert pool.checkedout() == baseline

    assert get_counts(database) == (2, 6)


def test_actual_batch_public_tables_preserved(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Ensure batch test writes remain inside the isolated schema."""

    before = get_public_counts(database)

    records = [
        payload,
        {
            **payload,
            "customer_id": 12348,
        },
    ]

    response = upload_batch(client, records)

    assert response.status_code == 200

    assert get_counts(database) == (2, 2)

    after = get_public_counts(database)

    assert after == before

def build_capacity_records(
    payload: dict[str, Any],
    row_count: int,
) -> list[dict[str, Any]]:
    """Generate deterministic synthetic customer feature records."""

    return [
        {
            **payload,
            "customer_id": 100000 + index,
            "recency_days": 1 + index % 180,
            "frequency": 1 + index % 50,
        }
        for index in range(row_count)
    ]


@pytest.mark.parametrize(
    "row_count",
    [100, 1000, 5000, 10000],
)
def test_actual_batch_capacity(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
    row_count: int,
) -> None:
    """Verify actual batch processing at increasing capacities."""

    records = build_capacity_records(
        payload,
        row_count,
    )

    content = build_batch_csv(records)

    settings = load_backend_settings()

    assert row_count <= settings.api.batch.max_rows

    assert (
        len(content)
        <= settings.api.batch.max_upload_bytes
    )

    public_before = get_public_counts(database)

    pool = database.engine.pool

    initial_connections = pool.checkedout()

    started_at = perf_counter()

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                f"capacity_{row_count}.csv",
                content,
                "text/csv",
            )
        },
    )

    elapsed_seconds = perf_counter() - started_at

    assert response.status_code == 200, response.text

    result = BatchPredictionResponse.model_validate_json(
        response.content
    )

    assert result.total_records == row_count

    assert result.successful_predictions == row_count

    assert len(result.predictions) == row_count

    expected_customer_ids = [
        record["customer_id"]
        for record in records
    ]

    actual_customer_ids = [
        prediction.customer_id
        for prediction in result.predictions
    ]

    assert actual_customer_ids == expected_customer_ids

    prediction_ids = [
        prediction.prediction_id
        for prediction in result.predictions
    ]

    assert len(set(prediction_ids)) == row_count

    assert all(
        prediction_id > 0
        for prediction_id in prediction_ids
    )

    assert get_counts(database) == (
        row_count,
        row_count,
    )

    with database.session() as session:

        stored_predictions = session.scalars(
            select(Prediction)
        ).all()

        stored_by_id = {
            record.prediction_id: record
            for record in stored_predictions
        }

        assert len(stored_by_id) == row_count

        for prediction in result.predictions:

            stored = stored_by_id[
                prediction.prediction_id
            ]

            for field, value in prediction.model_dump().items():

                if field == "predicted_clv":
                    assert stored.predicted_clv == Decimal(
                        str(value)
                    )
                else:
                    assert getattr(stored, field) == value

            assert stored.created_at is not None

    assert pool.checkedout() == initial_connections

    assert get_public_counts(database) == public_before

    throughput = row_count / elapsed_seconds

    print(
        f"\nCapacity: {row_count:,} records"
        f"\nCSV size: {len(content):,} bytes"
        f"\nResponse size: {len(response.content):,} bytes"
        f"\nProcessing time: {elapsed_seconds:.4f} seconds"
        f"\nThroughput: {throughput:.2f} records/second"
        f"\nPersisted predictions: {row_count:,}"
        f"\nDatabase consistency: PASSED"
        f"\nConnection pool recovery: PASSED"
        f"\nPermanent table protection: PASSED"
    )


def test_actual_batch_capacity_exceeded(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Reject oversized row counts without database writes."""

    settings = load_backend_settings()

    max_rows = settings.api.batch.max_rows

    records = build_capacity_records(
        payload,
        max_rows + 1,
    )

    content = build_batch_csv(records)

    assert (
        len(content)
        <= settings.api.batch.max_upload_bytes
    )

    public_before = get_public_counts(database)

    response = client.post(
        "/predict/batch",
        files={
            "file": (
                "capacity_exceeded.csv",
                content,
                "text/csv",
            )
        },
    )

    assert response.status_code == 413

    assert response.json() == {
        "detail": "CSV exceeds the configured row limit"
    }

    assert get_counts(database) == (0, 0)

    assert get_public_counts(database) == public_before

    print(
        f"\nConfigured maximum: {max_rows:,}"
        f"\nSubmitted records: {max_rows + 1:,}"
        f"\nHTTP status: {response.status_code}"
        f"\nDatabase writes: 0"
        f"\nCapacity limit enforcement: PASSED"
    )

def test_actual_single_prediction_latency(
    client: TestClient,
    database: DatabaseManager,
    payload: dict[str, Any],
) -> None:
    """Verify the PRD single-customer prediction latency target."""

    warmup_requests = 10
    measured_requests = 100
    target_p95_ms = 400.0

    public_before = get_public_counts(database)

    pool = database.engine.pool
    initial_connections = pool.checkedout()

    # Warm up the existing models and database connections.
    for _ in range(warmup_requests):

        response = client.post(
            "/predict",
            json=payload,
        )

        assert response.status_code == 200, response.text

    latencies_ms: list[float] = []
    prediction_ids: list[int] = []

    # Measure complete API prediction requests.
    for index in range(measured_requests):

        request = {
            **payload,
            "customer_id": 200000 + index,
        }

        started_at = perf_counter()

        response = client.post(
            "/predict",
            json=request,
        )

        elapsed_ms = (
            perf_counter() - started_at
        ) * 1000

        assert response.status_code == 200, response.text

        prediction = PredictionResponse.model_validate_json(
            response.content
        )

        assert prediction.customer_id == request["customer_id"]

        assert prediction.prediction_id > 0

        prediction_ids.append(
            prediction.prediction_id
        )

        latencies_ms.append(elapsed_ms)

    # Calculate latency distribution.
    percentiles = quantiles(
        latencies_ms,
        n=100,
        method="inclusive",
    )

    p95_ms = percentiles[94]
    p99_ms = percentiles[98]

    assert len(latencies_ms) == measured_requests

    assert len(set(prediction_ids)) == measured_requests

    assert get_counts(database) == (
        measured_requests + 1,
        measured_requests + warmup_requests,
    )

    assert pool.checkedout() == initial_connections

    assert get_public_counts(database) == public_before

    passed = p95_ms < target_p95_ms

    print(
        "\n=== SINGLE CUSTOMER API LATENCY ==="
        f"\nWarm-up requests: {warmup_requests}"
        f"\nMeasured requests: {measured_requests}"
        "\nSuccessful measured requests: "
        f"{len(latencies_ms)}"
        f"\nMinimum latency: {min(latencies_ms):.4f} ms"
        f"\nMean latency: {mean(latencies_ms):.4f} ms"
        f"\nMedian latency: {median(latencies_ms):.4f} ms"
        f"\np95 latency: {p95_ms:.4f} ms"
        f"\np99 latency: {p99_ms:.4f} ms"
        f"\nMaximum latency: {max(latencies_ms):.4f} ms"
        f"\nPRD p95 target: {target_p95_ms:.2f} ms"
        f"\nPersisted predictions: "
        f"{measured_requests + warmup_requests}"
        "\nConnection pool recovery: PASSED"
        "\nPermanent table protection: PASSED"
        f"\nLatency acceptance: "
        f"{'PASSED' if passed else 'FAILED'}"
    )

    assert passed, (
        f"Measured p95 latency {p95_ms:.4f} ms "
        f"does not satisfy the {target_p95_ms:.2f} ms target"
    )
