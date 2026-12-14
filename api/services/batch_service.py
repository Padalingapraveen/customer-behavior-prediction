"""Coordinate CSV batch prediction and database persistence."""

import logging
from time import perf_counter

from api.schemas.batch import BatchPredictionResponse
from api.services.csv_service import (
    CSVPredictionService,
    validate_filename,
)
from api.services.persistence_service import (
    PredictionPersistenceService,
)
from api.services.prediction_service import PredictionService


logger = logging.getLogger(__name__)


class BatchPredictionService:
    """Coordinate validated batch inference and persistence."""

    def __init__(
        self,
        csv_service: CSVPredictionService,
        prediction_service: PredictionService,
        persistence_service: PredictionPersistenceService,
    ) -> None:
        """Initialize the batch prediction dependencies."""

        self._csv_service = csv_service
        self._prediction_service = prediction_service
        self._persistence_service = persistence_service

    def predict(
        self,
        filename: str,
        content: bytes,
    ) -> BatchPredictionResponse:
        """Validate, predict and persist an uploaded CSV batch."""

        started_at = perf_counter()

        filename = validate_filename(filename)

        logger.info(
            "Batch prediction processing started"
        )

        requests = self._csv_service.parse(
            filename,
            content,
        )

        total_records = len(requests)

        logger.info(
            "Batch input validated: records=%d",
            total_records,
        )

        results = self._prediction_service.predict_batch(
            requests
        )

        predictions = self._persistence_service.persist_batch(
            results
        )

        response = BatchPredictionResponse(
            filename=filename,
            total_records=total_records,
            successful_predictions=len(predictions),
            predictions=predictions,
        )

        elapsed_ms = (
            perf_counter() - started_at
        ) * 1000

        logger.info(
            "Batch prediction completed: "
            "records=%d | elapsed_ms=%.3f",
            total_records,
            elapsed_ms,
        )

        return response