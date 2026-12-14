"""Actual PostgreSQL integration tests for prediction persistence."""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from threading import Barrier
from typing import Iterator
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.schema import CreateSchema, DropSchema

from api.database import (
    Base,
    DatabaseManager,
    create_database_manager,
)
from api.models import Customer, Prediction
from api.services import persistence_service
from api.services.persistence_service import (
    PredictionPersistenceError,
    PredictionPersistenceService,
)
from api.services.prediction_service import PredictionResult
from api.settings import load_backend_settings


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


@pytest.fixture
def database() -> Iterator[DatabaseManager]:
    """Provide an isolated PostgreSQL schema for each test."""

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

    schema = f"test_persistence_{uuid4().hex}"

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
def service(
    database: DatabaseManager,
) -> PredictionPersistenceService:
    """Return a persistence service using isolated PostgreSQL."""

    return PredictionPersistenceService(database)


@pytest.fixture
def result() -> PredictionResult:
    """Return a valid synthetic inference result."""

    return PredictionResult(
        customer_id=12347,
        prediction_date=date(2011, 9, 1),
        country="United Kingdom",
        prediction_horizon_days=90,
        churn_probability=0.2594243806492785,
        churn_threshold=0.5,
        churn_class=0,
        predicted_clv=375.9426491810555,
        churn_model_name="lightgbm",
        churn_experiment_id=(
            "eba34d01aebc441f937ec833131f505d"
        ),
        clv_model_name="clv_regression",
        clv_experiment_id=(
            "31290876c6a74d0783d5a04a05d23cbb"
        ),
    )


def get_counts(
    database: DatabaseManager,
) -> tuple[int, int]:
    """Count customers and predictions in the isolated schema."""

    with database.session() as session:

        customers = session.scalar(
            select(func.count()).select_from(Customer)
        )

        predictions = session.scalar(
            select(func.count()).select_from(Prediction)
        )

    return customers, predictions


def test_isolated_schema(
    database: DatabaseManager,
) -> None:
    """Verify ORM tables are redirected away from public."""

    options = database.engine.get_execution_options()

    schema = options["schema_translate_map"][None]

    assert schema.startswith("test_persistence_")
    assert schema != "public"

    with database.session() as session:

        tables = session.execute(
            text(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = :schema
                """
            ),
            {"schema": schema},
        ).scalars().all()

    assert set(tables) == {"customers", "predictions"}
    assert get_counts(database) == (0, 0)


def test_actual_single_persistence(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Persist and independently read a committed prediction."""

    response = service.persist(result)

    assert response.prediction_id > 0
    assert response.customer_id == result.customer_id

    assert get_counts(database) == (1, 1)

    with database.session() as session:

        record = session.get(
            Prediction,
            response.prediction_id,
        )

        customer = session.get(
            Customer,
            result.customer_id,
        )

        assert record is not None
        assert customer is not None

        assert customer.country == result.country

        assert record.predicted_clv == Decimal(
            str(result.predicted_clv)
        )

        assert record.churn_probability == result.churn_probability
        assert record.churn_threshold == result.churn_threshold
        assert record.churn_class == result.churn_class

        assert record.prediction_date == result.prediction_date
        assert record.prediction_horizon_days == 90

        assert record.churn_model_name == result.churn_model_name
        assert record.clv_model_name == result.clv_model_name

        assert (
            record.churn_experiment_id
            == result.churn_experiment_id
        )

        assert (
            record.clv_experiment_id
            == result.clv_experiment_id
        )

        assert record.created_at is not None


def test_existing_customer_reused(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Reuse an existing customer without duplicate insertion."""

    with database.transaction() as session:

        session.add(
            Customer(
                customer_id=result.customer_id,
                country=result.country,
            )
        )

    service.persist(result)

    assert get_counts(database) == (1, 1)


def test_existing_country_preserved(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Prevent incoming prediction data from overwriting country."""

    service.persist(result)

    changed = result.model_copy(
        update={"country": "France"}
    )

    service.persist(changed)

    with database.session() as session:

        customer = session.get(
            Customer,
            result.customer_id,
        )

        assert customer.country == "United Kingdom"

    assert get_counts(database) == (1, 2)


def test_prediction_history(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Preserve repeated predictions with separate identifiers."""

    first = service.persist(result)
    second = service.persist(result)

    assert first.prediction_id != second.prediction_id

    assert get_counts(database) == (1, 2)


@pytest.mark.parametrize(
    "value",
    [-468.32, 0.0, 375.9426491810555],
)
def test_actual_decimal_precision(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
    value: float,
) -> None:
    """Verify signed CLV precision after database round trip."""

    changed = result.model_copy(
        update={"predicted_clv": value}
    )

    response = service.persist(changed)

    with database.session() as session:

        record = session.get(
            Prediction,
            response.prediction_id,
        )

        assert isinstance(record.predicted_clv, Decimal)

        assert record.predicted_clv == Decimal(str(value))

    assert response.predicted_clv == value


@pytest.mark.parametrize(
    "batch_size",
    [1, 10, 100, 1000],
)
def test_actual_batch_persistence(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
    batch_size: int,
) -> None:
    """Persist batches and preserve response ordering."""

    results = [
        result.model_copy(
            update={"customer_id": 20000 + index}
        )
        for index in range(batch_size)
    ]

    responses = service.persist_batch(results)

    assert len(responses) == batch_size

    assert [
        response.customer_id
        for response in responses
    ] == [
        item.customer_id
        for item in results
    ]

    assert len({
        response.prediction_id
        for response in responses
    }) == batch_size

    assert get_counts(database) == (
        batch_size,
        batch_size,
    )


def test_batch_duplicate_customers(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Store multiple predictions with one customer record."""

    changed = result.model_copy(
        update={"country": "France"}
    )

    responses = service.persist_batch(
        [result, changed, result]
    )

    assert len(responses) == 3
    assert get_counts(database) == (1, 3)

    with database.session() as session:

        customer = session.get(
            Customer,
            result.customer_id,
        )

        assert customer.country == result.country


def test_invalid_batch_no_writes(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Reject invalid batches before any database changes."""

    invalid = result.model_copy(
        update={"churn_probability": 2.0}
    )

    with pytest.raises(ValidationError):
        service.persist_batch([result, invalid])

    assert get_counts(database) == (0, 0)


def test_actual_batch_rollback(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a database constraint failure rolls back all inserts."""

    original_builder = (
        persistence_service.build_prediction_record
    )

    def invalid_record(
        item: PredictionResult,
    ) -> Prediction:
        record = original_builder(item)

        if item.customer_id == 12348:
            record.churn_probability = 1.5

        return record

    monkeypatch.setattr(
        persistence_service,
        "build_prediction_record",
        invalid_record,
    )

    second = result.model_copy(
        update={"customer_id": 12348}
    )

    with pytest.raises(PredictionPersistenceError):
        service.persist_batch([result, second])

    assert get_counts(database) == (0, 0)


def test_response_failure_rollback(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failure after flush still rolls back database changes."""

    def fail_response(record: Prediction):
        assert record.prediction_id is not None

        raise RuntimeError(
            "Synthetic post-flush response failure"
        )

    monkeypatch.setattr(
        persistence_service,
        "build_prediction_response",
        fail_response,
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic post-flush response failure",
    ):
        service.persist(result)

    assert get_counts(database) == (0, 0)


def test_recovery_after_rollback(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the service remains usable after a failed transaction."""

    original_builder = (
        persistence_service.build_prediction_record
    )

    def invalid_record(
        item: PredictionResult,
    ) -> Prediction:
        record = original_builder(item)
        record.churn_class = 5

        return record

    with monkeypatch.context() as patch:

        patch.setattr(
            persistence_service,
            "build_prediction_record",
            invalid_record,
        )

        with pytest.raises(PredictionPersistenceError):
            service.persist(result)

    assert get_counts(database) == (0, 0)

    response = service.persist(result)

    assert response.prediction_id > 0
    assert get_counts(database) == (1, 1)


def test_concurrent_customer_insertion(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Handle simultaneous predictions for the same new customer."""

    barrier = Barrier(4, timeout=10)

    def persist_customer(index: int) -> int:
        barrier.wait()

        response = service.persist(result)

        return response.prediction_id

    with ThreadPoolExecutor(max_workers=4) as executor:

        identifiers = list(
            executor.map(
                persist_customer,
                range(4),
            )
        )

    assert len(set(identifiers)) == 4

    assert get_counts(database) == (1, 4)


def test_connection_pool_recovery(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Verify persistence returns connections to the pool."""

    pool = database.engine.pool

    initial = pool.checkedout()

    service.persist(result)

    assert pool.checkedout() == initial


def test_public_tables_preserved(
    database: DatabaseManager,
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Verify committed test predictions never reach public tables."""

    before = get_public_counts(database)

    service.persist(result)

    assert get_counts(database) == (1, 1)

    after = get_public_counts(database)

    assert after == before