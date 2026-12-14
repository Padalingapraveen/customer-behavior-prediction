
"""Integration tests for the actual PostgreSQL ORM schema."""

import os
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Iterator
from uuid import uuid4

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.database import Base, create_database_manager
from api.models import Customer, Prediction, Segment, Transaction
from api.schema_manager import APPLICATION_TABLES, EXPECTED_TABLES


@pytest.fixture(scope="module")
def database_connection() -> Iterator[Connection]:
    """Create an isolated PostgreSQL schema for integration tests."""
    if os.getenv("RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip("PostgreSQL integration testing is not enabled")

    manager = create_database_manager()
    schema = f"test_schema_{uuid4().hex}"

    try:
        assert manager.check_health()
        assert manager.engine.dialect.name == "postgresql"

        with manager.engine.connect() as connection:
            connection.execute(
                text(f'CREATE SCHEMA "{schema}"')
            )

            connection.execute(
                text(f'SET search_path TO "{schema}"')
            )

            connection.commit()

            try:
                Base.metadata.create_all(
                    bind=connection,
                    tables=list(APPLICATION_TABLES),
                    checkfirst=True,
                )

                connection.commit()

                yield connection

            finally:
                connection.rollback()

                connection.execute(
                    text("SET search_path TO public")
                )

                connection.execute(
                    text(f'DROP SCHEMA "{schema}" CASCADE')
                )

                connection.commit()

    finally:
        manager.dispose()


@pytest.fixture
def session(
    database_connection: Connection,
) -> Iterator[Session]:
    """Provide a database session with automatic rollback."""
    transaction = database_connection.begin()

    database_session = Session(
        bind=database_connection,
        join_transaction_mode="create_savepoint",
    )

    try:
        yield database_session

    finally:
        database_session.close()

        if transaction.is_active:
            transaction.rollback()


@pytest.fixture
def customer(session: Session) -> Customer:
    """Insert a valid synthetic customer."""
    record = Customer(
        customer_id=999001,
        country="United Kingdom",
    )

    session.add(record)
    session.flush()

    return record


def build_transaction(
    **overrides: Any,
) -> Transaction:
    """Build a synthetic transaction record."""
    values = {
        "customer_id": 999001,
        "invoice": "TEST-INVOICE",
        "stock_code": "TEST-PRODUCT",
        "description": "Integration test product",
        "quantity": 2,
        "invoice_date": datetime(2011, 8, 15, 10, 30),
        "price": Decimal("12.50"),
        "country": "United Kingdom",
        "is_administrative": False,
        "is_voucher": False,
        "requires_review": False,
        "is_cancellation": False,
        "has_customer_id": True,
        "is_valid_price": True,
        "transaction_type": "purchase",
        "transaction_value": Decimal("25.00"),
        "is_quantity_outlier": False,
        "is_price_outlier": False,
        "is_statistical_outlier": False,
    }

    values.update(overrides)

    return Transaction(**values)


def build_prediction(
    **overrides: Any,
) -> Prediction:
    """Build a synthetic prediction record."""
    values = {
        "customer_id": 999001,
        "prediction_date": date(2011, 9, 1),
        "prediction_horizon_days": 90,
        "churn_probability": 0.75,
        "churn_threshold": 0.5,
        "churn_class": 1,
        "predicted_clv": Decimal("450.25"),
        "churn_model_name": "lightgbm",
        "churn_experiment_id": "integration-churn",
        "clv_model_name": "clv_regression",
        "clv_experiment_id": "integration-clv",
    }

    values.update(overrides)

    return Prediction(**values)


def build_segment(
    **overrides: Any,
) -> Segment:
    """Build a synthetic segment assignment."""
    values = {
        "customer_id": 999001,
        "prediction_date": date(2011, 9, 1),
        "cluster_id": 2,
        "segment_name": "High-Value Active",
    }

    values.update(overrides)

    return Segment(**values)


def test_actual_tables(
    database_connection: Connection,
) -> None:
    """Verify that PostgreSQL contains all required tables."""
    inspector = inspect(database_connection)

    assert set(inspector.get_table_names()) == EXPECTED_TABLES

    database_connection.rollback()


@pytest.mark.parametrize(
    "table",
    APPLICATION_TABLES,
    ids=lambda table: table.name,
)
def test_actual_columns(
    database_connection: Connection,
    table: Any,
) -> None:
    """Verify actual database columns and nullability."""
    inspector = inspect(database_connection)

    actual = {
        column["name"]: column
        for column in inspector.get_columns(table.name)
    }

    assert set(actual) == set(table.columns.keys())

    for column in table.columns:
        assert actual[column.name]["nullable"] == column.nullable

    database_connection.rollback()


@pytest.mark.parametrize(
    "table",
    APPLICATION_TABLES,
    ids=lambda table: table.name,
)
def test_actual_primary_keys(
    database_connection: Connection,
    table: Any,
) -> None:
    """Verify actual PostgreSQL primary keys."""
    inspector = inspect(database_connection)

    actual = inspector.get_pk_constraint(table.name)

    assert actual["constrained_columns"] == list(
        table.primary_key.columns.keys()
    )

    database_connection.rollback()


@pytest.mark.parametrize(
    "table_name",
    ["transactions", "predictions", "segments"],
)
def test_actual_foreign_keys(
    database_connection: Connection,
    table_name: str,
) -> None:
    """Verify actual PostgreSQL foreign key definitions."""
    inspector = inspect(database_connection)

    foreign_keys = inspector.get_foreign_keys(table_name)

    assert len(foreign_keys) == 1

    foreign_key = foreign_keys[0]

    assert foreign_key["constrained_columns"] == [
        "customer_id"
    ]

    assert foreign_key["referred_table"] == "customers"

    assert foreign_key["referred_columns"] == [
        "customer_id"
    ]

    assert foreign_key["options"]["ondelete"] == "RESTRICT"

    database_connection.rollback()


def test_customer_persistence(
    session: Session,
    customer: Customer,
) -> None:
    """Verify customer persistence and generated timestamps."""
    session.expire_all()

    saved = session.get(Customer, customer.customer_id)

    assert saved is not None
    assert saved.country == "United Kingdom"
    assert saved.created_at is not None
    assert saved.created_at.tzinfo is not None


def test_duplicate_customer_rejected(
    session: Session,
    customer: Customer,
) -> None:
    """Reject duplicate customer primary keys."""
    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(
                Customer(
                    customer_id=customer.customer_id,
                    country="France",
                )
            )

            session.flush()


def test_negative_customer_id_rejected(
    session: Session,
) -> None:
    """Reject invalid customer identifiers."""
    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(
                Customer(
                    customer_id=-1,
                    country="United Kingdom",
                )
            )

            session.flush()


def test_transaction_persistence(
    session: Session,
    customer: Customer,
) -> None:
    """Verify transaction values and customer relationship."""
    record = build_transaction()

    session.add(record)
    session.flush()

    record_id = record.transaction_id

    session.expire_all()

    saved = session.get(Transaction, record_id)

    assert saved is not None
    assert saved.quantity == 2
    assert saved.price == Decimal("12.50")
    assert saved.transaction_value == Decimal("25.00")
    assert saved.customer.customer_id == customer.customer_id


def test_negative_transaction_values(
    session: Session,
    customer: Customer,
) -> None:
    """Preserve valid cancellation and return values."""
    record = build_transaction(
        invoice="CTEST-INVOICE",
        quantity=-2,
        is_cancellation=True,
        transaction_type="return",
        transaction_value=Decimal("-25.00"),
    )

    session.add(record)
    session.flush()
    session.refresh(record)

    assert record.quantity == -2
    assert record.transaction_value == Decimal("-25.00")


def test_anonymous_transaction(
    session: Session,
) -> None:
    """Preserve anonymous transactions and missing descriptions."""
    record = build_transaction(
        customer_id=None,
        has_customer_id=False,
        description=None,
    )

    session.add(record)
    session.flush()
    session.refresh(record)

    assert record.customer_id is None
    assert record.customer is None
    assert record.description is None


def test_multiple_invoice_lines(
    session: Session,
    customer: Customer,
) -> None:
    """Allow multiple products within the same invoice."""
    first = build_transaction()

    second = build_transaction(
        stock_code="SECOND-PRODUCT",
    )

    session.add_all([first, second])
    session.flush()

    assert first.invoice == second.invoice

    assert first.transaction_id != second.transaction_id


@pytest.mark.parametrize(
    "customer_id,has_customer_id",
    [
        (None, True),
        (999001, False),
    ],
)
def test_inconsistent_customer_flag(
    session: Session,
    customer: Customer,
    customer_id: int | None,
    has_customer_id: bool,
) -> None:
    """Reject inconsistent customer identification flags."""
    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(
                build_transaction(
                    customer_id=customer_id,
                    has_customer_id=has_customer_id,
                )
            )

            session.flush()


@pytest.mark.parametrize(
    "builder",
    [
        build_transaction,
        build_prediction,
        build_segment,
    ],
)
def test_unknown_customer_rejected(
    session: Session,
    builder: Any,
) -> None:
    """Reject records referencing nonexistent customers."""
    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(
                builder(customer_id=999999)
            )

            session.flush()


def test_prediction_persistence(
    session: Session,
    customer: Customer,
) -> None:
    """Verify prediction values and model provenance."""
    record = build_prediction()

    session.add(record)
    session.flush()
    session.refresh(record)

    assert record.churn_probability == pytest.approx(0.75)
    assert record.churn_class == 1
    assert record.predicted_clv == Decimal("450.25")

    assert record.churn_model_name == "lightgbm"
    assert record.churn_experiment_id == "integration-churn"

    assert record.clv_model_name == "clv_regression"
    assert record.clv_experiment_id == "integration-clv"


def test_negative_clv_supported(
    session: Session,
    customer: Customer,
) -> None:
    """Preserve legitimate negative CLV predictions."""
    record = build_prediction(
        predicted_clv=Decimal("-125.50"),
    )

    session.add(record)
    session.flush()
    session.refresh(record)

    assert record.predicted_clv == Decimal("-125.50")


@pytest.mark.parametrize(
    "overrides",
    [
        {"churn_probability": -0.01},
        {"churn_probability": 1.01},
        {"churn_probability": float("nan")},
        {"churn_probability": float("inf")},
        {"churn_threshold": 0.0},
        {"churn_threshold": 1.0},
        {"churn_threshold": float("nan")},
        {"churn_class": 2},
        {"churn_class": 0},
        {"churn_probability": 0.25},
        {"prediction_horizon_days": 0},
        {"prediction_horizon_days": -90},
    ],
)
def test_invalid_predictions_rejected(
    session: Session,
    customer: Customer,
    overrides: dict[str, Any],
) -> None:
    """Verify PostgreSQL prediction constraints."""
    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(
                build_prediction(**overrides)
            )

            session.flush()


@pytest.mark.parametrize(
    "probability,expected_class",
    [
        (0.0, 0),
        (0.4999, 0),
        (0.5, 1),
        (1.0, 1),
    ],
)
def test_valid_probability_boundaries(
    session: Session,
    customer: Customer,
    probability: float,
    expected_class: int,
) -> None:
    """Verify valid probability and classification boundaries."""
    record = build_prediction(
        churn_probability=probability,
        churn_class=expected_class,
    )

    session.add(record)
    session.flush()
    session.refresh(record)

    assert record.churn_probability == pytest.approx(probability)
    assert record.churn_class == expected_class


def test_prediction_history(
    session: Session,
    customer: Customer,
) -> None:
    """Preserve repeated predictions without overwriting history."""
    first = build_prediction()

    second = build_prediction(
        churn_probability=0.8,
    )

    session.add_all([first, second])
    session.flush()

    assert first.prediction_id != second.prediction_id


def test_segment_persistence(
    session: Session,
    customer: Customer,
) -> None:
    """Verify customer segment persistence."""
    record = build_segment()

    session.add(record)
    session.flush()
    session.refresh(record)

    assert record.cluster_id == 2
    assert record.segment_name == "High-Value Active"


def test_duplicate_segment_rejected(
    session: Session,
    customer: Customer,
) -> None:
    """Reject duplicate segment assignments at the same cutoff."""
    session.add(build_segment())
    session.flush()

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(build_segment())
            session.flush()


def test_negative_cluster_rejected(
    session: Session,
    customer: Customer,
) -> None:
    """Reject invalid negative cluster identifiers."""
    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.add(
                build_segment(cluster_id=-1)
            )

            session.flush()


def test_segment_history(
    session: Session,
    customer: Customer,
) -> None:
    """Allow assignments at different prediction dates."""
    first = build_segment()

    second = build_segment(
        prediction_date=date(2011, 10, 1),
    )

    session.add_all([first, second])
    session.flush()

    assert first.segment_id != second.segment_id


@pytest.mark.parametrize(
    "builder",
    [
        build_transaction,
        build_prediction,
        build_segment,
    ],
)
def test_customer_deletion_restricted(
    session: Session,
    customer: Customer,
    builder: Any,
) -> None:
    """Prevent deletion of customers with dependent records."""
    session.add(builder())
    session.flush()

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.delete(customer)
            session.flush()


def test_schema_creation_idempotent(
    session: Session,
    customer: Customer,
) -> None:
    """Verify repeated table creation preserves existing records."""
    session.add(build_prediction())
    session.flush()

    Base.metadata.create_all(
        bind=session.connection(),
        tables=list(APPLICATION_TABLES),
        checkfirst=True,
    )

    saved = session.get(
        Customer,
        customer.customer_id,
    )

    predictions = session.scalars(
        select(Prediction).where(
            Prediction.customer_id == customer.customer_id
        )
    ).all()

    assert saved is not None
    assert len(predictions) == 1


def test_transaction_rollback(
    database_connection: Connection,
) -> None:
    """Verify rolled-back customer records are not persisted."""
    with Session(bind=database_connection) as session:
        session.add(
            Customer(
                customer_id=999002,
                country="United Kingdom",
            )
        )

        session.flush()

        assert session.get(Customer, 999002) is not None

        session.rollback()

        assert session.get(Customer, 999002) is None

    database_connection.rollback()
