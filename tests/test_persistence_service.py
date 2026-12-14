"""Unit tests for PostgreSQL prediction persistence."""

from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError

from api.database import DatabaseManager
from api.models import Prediction
from api.schemas.prediction import PredictionResponse
from api.services import persistence_service
from api.services.persistence_service import (
    PredictionPersistenceError,
    PredictionPersistenceService,
    build_prediction_record,
    build_prediction_response,
    ensure_customers,
    validate_prediction_results,
)
from api.services.prediction_service import PredictionResult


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


@pytest.fixture
def database() -> MagicMock:
    """Return a controlled database transaction manager."""

    manager = MagicMock(spec=DatabaseManager)

    session = manager.transaction.return_value.__enter__.return_value

    manager.transaction.return_value.__exit__.return_value = False

    def assign_identifiers() -> None:
        """Simulate identifiers assigned during database flush."""

        records = session.add_all.call_args.args[0]

        for index, record in enumerate(records, start=1):
            record.prediction_id = index

    session.flush.side_effect = assign_identifiers

    return manager


@pytest.fixture
def session(database: MagicMock) -> MagicMock:
    """Return the controlled transaction session."""

    return (
        database.transaction.return_value
        .__enter__.return_value
    )


@pytest.fixture
def service(
    database: MagicMock,
) -> PredictionPersistenceService:
    """Return the persistence service."""

    return PredictionPersistenceService(database)


def test_valid_results(result: PredictionResult) -> None:
    """Accept and revalidate valid prediction results."""

    validated = validate_prediction_results([result])

    assert validated == [result]
    assert validated[0] is not result


def test_empty_results() -> None:
    """Reject empty persistence input."""

    with pytest.raises(ValueError, match="At least one"):
        validate_prediction_results([])


@pytest.mark.parametrize(
    "invalid",
    [None, {}, 123, "prediction"],
)
def test_invalid_result_type(invalid: object) -> None:
    """Reject unsupported persistence input types."""

    with pytest.raises(TypeError, match="Expected PredictionResult"):
        validate_prediction_results([invalid])


@pytest.mark.parametrize(
    "changes",
    [
        {"customer_id": 0},
        {"churn_probability": -0.1},
        {"churn_probability": 1.1},
        {"churn_probability": float("nan")},
        {"churn_threshold": 0.0},
        {"churn_threshold": 1.0},
        {"churn_class": 1},
        {"predicted_clv": float("inf")},
        {"prediction_horizon_days": 180},
        {"country": ""},
        {"churn_model_name": ""},
        {"clv_experiment_id": ""},
    ],
)
def test_corrupted_result(
    result: PredictionResult,
    changes: dict,
) -> None:
    """Reject corrupted results before database access."""

    invalid = result.model_copy(update=changes)

    with pytest.raises(ValidationError):
        validate_prediction_results([invalid])


def test_prediction_record_mapping(
    result: PredictionResult,
) -> None:
    """Verify all prediction fields map to the ORM record."""

    record = build_prediction_record(result)

    assert isinstance(record, Prediction)
    assert record.prediction_id is None

    expected = result.model_dump(exclude={"country"})

    for field, value in expected.items():

        if field == "predicted_clv":
            assert getattr(record, field) == Decimal(str(value))
        else:
            assert getattr(record, field) == value


@pytest.mark.parametrize(
    "value",
    [
        375.9426491810555,
        -468.32,
        0.0,
        117634.53,
        0.000000001,
    ],
)
def test_decimal_conversion(
    result: PredictionResult,
    value: float,
) -> None:
    """Preserve the decimal representation of model output."""

    changed = result.model_copy(
        update={"predicted_clv": value}
    )

    record = build_prediction_record(changed)

    assert isinstance(record.predicted_clv, Decimal)
    assert record.predicted_clv == Decimal(str(value))


def test_response_mapping(
    result: PredictionResult,
) -> None:
    """Map a flushed ORM record into a validated response."""

    record = build_prediction_record(result)
    record.prediction_id = 100

    response = build_prediction_response(record)

    assert isinstance(response, PredictionResponse)
    assert response.prediction_id == 100

    assert response.model_dump(
        exclude={"prediction_id"}
    ) == result.model_dump(exclude={"country"})


def test_missing_prediction_id(
    result: PredictionResult,
) -> None:
    """Reject responses without a database-generated identifier."""

    record = build_prediction_record(result)

    with pytest.raises(ValidationError):
        build_prediction_response(record)


def test_ensure_customers(
    session: MagicMock,
    result: PredictionResult,
) -> None:
    """Verify PostgreSQL conflict-safe customer insertion."""

    ensure_customers(session, [result])

    session.execute.assert_called_once()

    statement = session.execute.call_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect()
    )

    sql = str(compiled)

    assert "INSERT INTO customers" in sql
    assert "ON CONFLICT (customer_id) DO NOTHING" in sql

    assert result.customer_id in compiled.params.values()
    assert result.country in compiled.params.values()


def test_customer_deduplication(
    session: MagicMock,
    result: PredictionResult,
) -> None:
    """Insert one customer entry per unique identifier."""

    changed = result.model_copy(
        update={"country": "France"}
    )

    ensure_customers(
        session,
        [result, changed],
    )

    statement = session.execute.call_args.args[0]

    params = statement.compile(
        dialect=postgresql.dialect()
    ).params

    assert list(params.values()).count(
        result.customer_id
    ) == 1

    assert "United Kingdom" in params.values()
    assert "France" not in params.values()


def test_customer_insertion_order(
    session: MagicMock,
    result: PredictionResult,
) -> None:
    """Insert customer identifiers in consistent sorted order."""

    results = [
        result.model_copy(
            update={"customer_id": customer_id}
        )
        for customer_id in [300, 100, 200]
    ]

    ensure_customers(session, results)

    statement = session.execute.call_args.args[0]

    params = statement.compile(
        dialect=postgresql.dialect()
    ).params

    customer_ids = [
        value
        for key, value in params.items()
        if key.startswith("customer_id")
    ]

    assert customer_ids == [100, 200, 300]


def test_single_persistence(
    service: PredictionPersistenceService,
    database: MagicMock,
    session: MagicMock,
    result: PredictionResult,
) -> None:
    """Persist one prediction and return its generated identifier."""

    response = service.persist(result)

    assert response.prediction_id == 1
    assert response.customer_id == result.customer_id

    assert response.predicted_clv == result.predicted_clv
    assert response.churn_probability == result.churn_probability

    database.transaction.assert_called_once()
    session.execute.assert_called_once()
    session.add_all.assert_called_once()
    session.flush.assert_called_once()

    database.transaction.return_value.__exit__.assert_called_once_with(
        None,
        None,
        None,
    )


def test_batch_persistence(
    service: PredictionPersistenceService,
    database: MagicMock,
    session: MagicMock,
    result: PredictionResult,
) -> None:
    """Persist an ordered batch using one transaction."""

    results = [
        result.model_copy(
            update={"customer_id": customer_id}
        )
        for customer_id in [300, 100, 200]
    ]

    responses = service.persist_batch(results)

    assert len(responses) == 3

    assert [
        response.customer_id
        for response in responses
    ] == [300, 100, 200]

    assert [
        response.prediction_id
        for response in responses
    ] == [1, 2, 3]

    database.transaction.assert_called_once()
    session.flush.assert_called_once()


def test_repeated_customer_predictions(
    service: PredictionPersistenceService,
    result: PredictionResult,
) -> None:
    """Preserve multiple predictions for the same customer."""

    responses = service.persist_batch(
        [result, result, result]
    )

    assert len(responses) == 3

    assert len({
        response.prediction_id
        for response in responses
    }) == 3

    assert all(
        response.customer_id == result.customer_id
        for response in responses
    )


def test_empty_batch_no_transaction(
    service: PredictionPersistenceService,
    database: MagicMock,
) -> None:
    """Reject empty input without opening a transaction."""

    with pytest.raises(ValueError):
        service.persist_batch([])

    database.transaction.assert_not_called()


def test_invalid_batch_no_transaction(
    service: PredictionPersistenceService,
    database: MagicMock,
    result: PredictionResult,
) -> None:
    """Validate the entire batch before database access."""

    invalid = result.model_copy(
        update={"customer_id": -1}
    )

    with pytest.raises(ValidationError):
        service.persist_batch([result, invalid])

    database.transaction.assert_not_called()


@pytest.mark.parametrize(
    "operation",
    ["execute", "add_all", "flush"],
)
def test_database_operation_failure(
    service: PredictionPersistenceService,
    database: MagicMock,
    session: MagicMock,
    result: PredictionResult,
    operation: str,
) -> None:
    """Convert SQLAlchemy failures into controlled service errors."""

    getattr(session, operation).side_effect = SQLAlchemyError(
        "Synthetic database failure"
    )

    with pytest.raises(
        PredictionPersistenceError,
        match="Unable to persist",
    ) as error:
        service.persist(result)

    assert isinstance(
        error.value.__cause__,
        SQLAlchemyError,
    )

    database.transaction.return_value.__exit__.assert_called_once()


def test_transaction_entry_failure(
    service: PredictionPersistenceService,
    database: MagicMock,
    result: PredictionResult,
) -> None:
    """Handle database connection or transaction entry failure."""

    database.transaction.return_value.__enter__.side_effect = (
        SQLAlchemyError("Connection unavailable")
    )

    with pytest.raises(PredictionPersistenceError):
        service.persist(result)


def test_commit_failure(
    service: PredictionPersistenceService,
    database: MagicMock,
    result: PredictionResult,
) -> None:
    """Prevent successful responses when transaction commit fails."""

    database.transaction.return_value.__exit__.side_effect = (
        SQLAlchemyError("Commit failed")
    )

    with pytest.raises(PredictionPersistenceError):
        service.persist(result)


def test_response_validation_failure(
    service: PredictionPersistenceService,
    database: MagicMock,
    session: MagicMock,
    result: PredictionResult,
) -> None:
    """Ensure invalid generated identifiers abort persistence."""

    session.flush.side_effect = None

    with pytest.raises(ValidationError):
        service.persist(result)

    exit_args = (
        database.transaction.return_value
        .__exit__.call_args.args
    )

    assert exit_args[0] is ValidationError


def test_success_logging(
    service: PredictionPersistenceService,
    result: PredictionResult,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify successful persistence logging."""

    with caplog.at_level("INFO"):
        service.persist(result)

    assert "Prediction persistence started" in caplog.text
    assert "Prediction persistence completed" in caplog.text
    assert "records=1" in caplog.text
    assert "duration_ms=" in caplog.text


def test_failure_logging(
    service: PredictionPersistenceService,
    session: MagicMock,
    result: PredictionResult,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify database failures are logged without success messages."""

    session.flush.side_effect = SQLAlchemyError(
        "Synthetic failure"
    )

    with caplog.at_level("INFO"):
        with pytest.raises(PredictionPersistenceError):
            service.persist(result)

    assert "Prediction persistence failed" in caplog.text
    assert "Prediction persistence completed" not in caplog.text


def test_response_failure_inside_transaction(
    service: PredictionPersistenceService,
    database: MagicMock,
    result: PredictionResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify response mapping errors reach the transaction manager."""

    def fail_response(record: Prediction) -> PredictionResponse:
        raise RuntimeError("Synthetic response mapping failure")

    monkeypatch.setattr(
        persistence_service,
        "build_prediction_response",
        fail_response,
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic response mapping failure",
    ):
        service.persist(result)

    exit_args = (
        database.transaction.return_value
        .__exit__.call_args.args
    )

    assert exit_args[0] is RuntimeError