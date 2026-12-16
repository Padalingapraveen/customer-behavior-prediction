"""Validate CSV uploads and communicate with the existing prediction API."""

import logging
from collections.abc import Mapping
from typing import Any

import httpx
import pandas as pd
from pydantic import ValidationError

from api.schemas.batch import BatchPredictionResponse
from api.services.csv_service import (
    CSVPredictionService,
    validate_filename,
)
from api.settings import APISettings

logger = logging.getLogger(__name__)


class BatchClientError(RuntimeError):
    """Represent a batch request failure or uncertain processing outcome."""

    def __init__(self, message: str, *, outcome_uncertain: bool = False) -> None:
        """Retain whether the backend may already have persisted predictions."""
        super().__init__(message)
        self.outcome_uncertain = outcome_uncertain


def submit_batch(
    filename: str,
    content: bytes,
    api_config: Mapping[str, Any],
    *,
    client: httpx.Client,
) -> BatchPredictionResponse:
    """Validate input, submit once, and reconcile the ordered API response.

    The supplied HTTP client owns its connection lifecycle and timeout.
    No retries are performed by this service.
    """
    settings = APISettings.model_validate(dict(api_config))
    filename = validate_filename(filename)
    requests = CSVPredictionService(settings.batch).parse(filename, content)

    try:
        response = client.post(
            "/predict/batch",
            files={"file": (filename, content, "text/csv")},
            follow_redirects=False,
        )
    except httpx.RequestError as exc:
        logger.warning("Batch request transport failure: %s", type(exc).__name__)
        raise BatchClientError(
            "Batch response unavailable. Predictions may already be saved. "
            "Check the backend before submitting again.",
            outcome_uncertain=True,
        ) from exc

    if response.status_code != 200:
        messages = {
            413: "CSV exceeds the backend upload limits.",
            422: "Backend rejected the CSV input.",
            500: "Backend reported a prediction processing failure.",
            503: "Backend reported that prediction processing is unavailable.",
        }
        message = messages.get(response.status_code, "Unexpected backend response.")
        uncertain = response.status_code not in (413, 422)
        if uncertain:
            message += " Check the backend before submitting again."
        logger.warning("Batch request rejected: status=%d", response.status_code)
        raise BatchClientError(message, outcome_uncertain=uncertain)

    try:
        result = BatchPredictionResponse.model_validate_json(response.content)
    except ValidationError as exc:
        raise BatchClientError(
            "Invalid batch response. Predictions may already be saved. "
            "Check the backend before submitting again.",
            outcome_uncertain=True,
        ) from exc

    expected = [(item.customer_id, item.prediction_date) for item in requests]
    actual = [(item.customer_id, item.prediction_date) for item in result.predictions]
    if result.filename != filename or actual != expected:
        raise BatchClientError(
            "Batch response does not match the uploaded records. "
            "Check the backend before submitting again.",
            outcome_uncertain=True,
        )
    logger.info("Batch response verified: records=%d", result.total_records)
    return result


def batch_results_frame(result: BatchPredictionResponse) -> pd.DataFrame:
    """Convert validated predictions to an ordered, report-ready table."""
    return pd.DataFrame([item.model_dump(mode="json") for item in result.predictions])


def summarize_batch(result: BatchPredictionResponse) -> dict[str, int | float]:
    """Summarize prediction records, including repeated customer identities."""
    frame = batch_results_frame(result)
    count = len(frame)
    churn = int(frame["churn_class"].sum())
    return {
        "total_records": count,
        "unique_customers": int(frame["customer_id"].nunique()),
        "predicted_churn_records": churn,
        "predicted_non_churn_records": count - churn,
        "churn_rate": churn / count,
        "total_predicted_clv": float(frame["predicted_clv"].sum()),
    }
