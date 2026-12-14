"""Expose customer prediction operations."""

import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.dependencies import (
    BatchServiceDependency,
    PersistenceServiceDependency,
    PredictionServiceDependency,
    SettingsDependency,
)
from api.schemas.batch import BatchPredictionResponse
from api.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
)
from api.services import (
    PredictionInferenceError,
    PredictionPersistenceError,
)
from api.services.csv_service import (
    CSVLimitError,
    CSVValidationError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    tags=["Predictions"],
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        500: {
            "description": "Prediction processing failed",
        },
        503: {
            "description": "Prediction service unavailable",
        },
    },
)
def predict_customer(
    request: PredictionRequest,
    prediction_service: PredictionServiceDependency,
    persistence_service: PersistenceServiceDependency,
) -> PredictionResponse:
    """Generate and persist a single customer prediction."""

    try:
        result = prediction_service.predict(request)

    except PredictionInferenceError as exc:
        logger.error(
            "Customer prediction inference failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate customer prediction",
        ) from exc

    try:
        response = persistence_service.persist(result)

    except PredictionPersistenceError as exc:
        logger.error(
            "Customer prediction persistence failed"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to persist customer prediction",
        ) from exc

    return response


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses={
        413: {
            "description": "CSV upload exceeds configured limits",
        },
        422: {
            "description": "Invalid CSV prediction input",
        },
        500: {
            "description": "Batch prediction processing failed",
        },
        503: {
            "description": "Prediction service unavailable",
        },
    },
)
def predict_batch(
    file: Annotated[UploadFile, File()],
    batch_service: BatchServiceDependency,
    settings: SettingsDependency,
) -> BatchPredictionResponse:
    """Generate and persist predictions from a CSV upload."""

    try:
        max_bytes = settings.api.batch.max_upload_bytes

        content = file.file.read(max_bytes + 1)

        if len(content) > max_bytes:
            raise CSVLimitError(
                "CSV file exceeds the configured upload size limit"
            )

        return batch_service.predict(
            filename=file.filename or "",
            content=content,
        )

    except CSVLimitError as exc:
        logger.warning("CSV batch upload limit exceeded")

        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from exc

    except CSVValidationError as exc:
        logger.warning("Invalid CSV batch upload rejected")

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except PredictionInferenceError as exc:
        logger.error("Batch prediction inference failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate customer predictions",
        ) from exc

    except PredictionPersistenceError as exc:
        logger.error("Batch prediction persistence failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to persist customer predictions",
        ) from exc

    finally:
        file.file.close()
