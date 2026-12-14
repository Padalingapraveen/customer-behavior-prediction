"""Persist validated customer predictions in PostgreSQL."""

import logging
from collections.abc import Sequence
from decimal import Decimal
from time import perf_counter

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from api.database import DatabaseManager
from api.models import Customer, Prediction
from api.schemas.prediction import PredictionResponse
from api.services.prediction_service import PredictionResult


logger = logging.getLogger(__name__)


class PredictionPersistenceError(RuntimeError):
    """Represent a database prediction persistence failure."""


def validate_prediction_results(
    results: Sequence[PredictionResult],
) -> list[PredictionResult]:
    """Validate prediction results before database operations."""

    if not results:
        raise ValueError(
            "At least one prediction result is required"
        )

    validated_results = []

    for result in results:

        if not isinstance(result, PredictionResult):
            raise TypeError("Expected PredictionResult")

        validated = PredictionResult.model_validate(
            result.model_dump()
        )

        validated_results.append(validated)

    return validated_results


def ensure_customers(
    session: Session,
    results: Sequence[PredictionResult],
) -> None:
    """Insert missing customers without modifying existing records."""

    customers: dict[int, str] = {}

    for result in results:
        customers.setdefault(
            result.customer_id,
            result.country,
        )

    # Consistent ordering reduces concurrent lock conflicts.
    records = [
        {
            "customer_id": customer_id,
            "country": customers[customer_id],
        }
        for customer_id in sorted(customers)
    ]

    statement = insert(Customer).values(records)

    statement = statement.on_conflict_do_nothing(
        index_elements=[Customer.customer_id]
    )

    session.execute(statement)


def build_prediction_record(
    result: PredictionResult,
) -> Prediction:
    """Convert an inference result into a database record."""

    return Prediction(
        customer_id=result.customer_id,
        prediction_date=result.prediction_date,
        prediction_horizon_days=(
            result.prediction_horizon_days
        ),
        churn_probability=result.churn_probability,
        churn_threshold=result.churn_threshold,
        churn_class=result.churn_class,
        predicted_clv=Decimal(
            str(result.predicted_clv)
        ),
        churn_model_name=result.churn_model_name,
        churn_experiment_id=result.churn_experiment_id,
        clv_model_name=result.clv_model_name,
        clv_experiment_id=result.clv_experiment_id,
    )


def build_prediction_response(
    record: Prediction,
) -> PredictionResponse:
    """Convert a flushed database record into a response."""

    return PredictionResponse(
        prediction_id=record.prediction_id,
        customer_id=record.customer_id,
        prediction_date=record.prediction_date,
        prediction_horizon_days=(
            record.prediction_horizon_days
        ),
        churn_probability=record.churn_probability,
        churn_threshold=record.churn_threshold,
        churn_class=record.churn_class,
        predicted_clv=float(record.predicted_clv),
        churn_model_name=record.churn_model_name,
        churn_experiment_id=record.churn_experiment_id,
        clv_model_name=record.clv_model_name,
        clv_experiment_id=record.clv_experiment_id,
    )


class PredictionPersistenceService:
    """Persist single and batch customer predictions."""

    def __init__(
        self,
        database: DatabaseManager,
    ) -> None:
        """Initialize the service with an existing database manager."""

        self._database = database

    def persist(
        self,
        result: PredictionResult,
    ) -> PredictionResponse:
        """Persist one prediction in a database transaction."""

        return self.persist_batch([result])[0]

    def persist_batch(
        self,
        results: Sequence[PredictionResult],
    ) -> list[PredictionResponse]:
        """Persist an ordered batch within one atomic transaction."""

        started = perf_counter()

        validated = validate_prediction_results(
            list(results)
        )

        row_count = len(validated)

        logger.info(
            "Prediction persistence started: records=%d",
            row_count,
        )

        try:

            with self._database.transaction() as session:

                ensure_customers(
                    session,
                    validated,
                )

                records = [
                    build_prediction_record(result)
                    for result in validated
                ]

                session.add_all(records)

                # Obtain actual PostgreSQL-generated identifiers.
                session.flush()

                responses = [
                    build_prediction_response(record)
                    for record in records
                ]

            # The transaction has committed successfully here.

        except SQLAlchemyError as exc:

            logger.error(
                "Prediction persistence failed: records=%d",
                row_count,
            )

            raise PredictionPersistenceError(
                "Unable to persist customer predictions"
            ) from exc

        elapsed_ms = (
            perf_counter() - started
        ) * 1000

        logger.info(
            "Prediction persistence completed: "
            "records=%d | duration_ms=%.3f",
            row_count,
            elapsed_ms,
        )

        return responses