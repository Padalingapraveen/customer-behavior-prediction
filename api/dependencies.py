"""Provide reusable FastAPI application dependencies."""

from typing import Annotated

from fastapi import Depends, HTTPException, Request

from api.database import DatabaseManager
from api.lifecycle import ApplicationResources
from api.model_registry import ModelRegistry
from api.services import (
    PredictionPersistenceService,
    PredictionService,
)
from api.settings import BackendSettings
from api.services.batch_service import BatchPredictionService
from api.services.csv_service import CSVPredictionService

def get_resources(
    request: Request,
) -> ApplicationResources:
    """Retrieve initialized application resources."""

    resources = getattr(
        request.app.state,
        "resources",
        None,
    )

    if not isinstance(
        resources,
        ApplicationResources,
    ):
        raise HTTPException(
            status_code=503,
            detail="Application resources unavailable",
        )

    return resources


ResourcesDependency = Annotated[
    ApplicationResources,
    Depends(get_resources),
]


def get_database(
    resources: ResourcesDependency,
) -> DatabaseManager:
    """Return the initialized database manager."""

    return resources.database


def get_model_registry(
    resources: ResourcesDependency,
) -> ModelRegistry:
    """Return the initialized model registry."""

    return resources.registry


def get_prediction_service(
    resources: ResourcesDependency,
) -> PredictionService:
    """Return the initialized inference service."""

    return resources.prediction_service


def get_persistence_service(
    resources: ResourcesDependency,
) -> PredictionPersistenceService:
    """Return the initialized persistence service."""

    return resources.persistence_service


def get_settings(
    resources: ResourcesDependency,
) -> BackendSettings:
    """Return the initialized backend settings."""

    return resources.settings


DatabaseDependency = Annotated[
    DatabaseManager,
    Depends(get_database),
]

RegistryDependency = Annotated[
    ModelRegistry,
    Depends(get_model_registry),
]

PredictionServiceDependency = Annotated[
    PredictionService,
    Depends(get_prediction_service),
]

PersistenceServiceDependency = Annotated[
    PredictionPersistenceService,
    Depends(get_persistence_service),
]

SettingsDependency = Annotated[
    BackendSettings,
    Depends(get_settings),
]

def get_batch_service(
    resources: ResourcesDependency,
) -> BatchPredictionService:
    """Return batch inference using initialized application resources."""

    csv_service = CSVPredictionService(
        resources.settings.api.batch
    )

    return BatchPredictionService(
        csv_service=csv_service,
        prediction_service=resources.prediction_service,
        persistence_service=resources.persistence_service,
    )


BatchServiceDependency = Annotated[
    BatchPredictionService,
    Depends(get_batch_service),
]