"""Manage FastAPI application startup and shutdown."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from api.database import (
    DatabaseManager,
    create_database_manager,
)
from api.model_registry import (
    ModelRegistry,
    load_model_registry,
)
from api.schema_manager import verify_schema
from api.services import (
    PredictionPersistenceService,
    PredictionService,
)
from api.settings import (
    BackendSettings,
    load_backend_settings,
)
from src.utils.logger import configure_logging


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ApplicationResources:
    """Hold initialized backend application resources."""

    settings: BackendSettings
    database: DatabaseManager
    registry: ModelRegistry
    prediction_service: PredictionService
    persistence_service: PredictionPersistenceService


@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncIterator[None]:
    """Initialize application resources and release them safely."""

    configure_logging()

    logger.info("API application startup initiated")

    database: DatabaseManager | None = None

    app.state.resources = None

    try:
        settings = load_backend_settings()

        logger.info("Backend settings loaded")

        database = create_database_manager(settings)

        if not database.check_health():
            raise RuntimeError(
                "Database readiness verification failed"
            )

        logger.info("Database connection verified")

        verify_schema(database.engine)

        logger.info("Database schema verified")

        registry = load_model_registry()

        logger.info("Serving model registry loaded")

        prediction_service = PredictionService(
            registry
        )

        persistence_service = PredictionPersistenceService(
            database
        )

        app.state.resources = ApplicationResources(
            settings=settings,
            database=database,
            registry=registry,
            prediction_service=prediction_service,
            persistence_service=persistence_service,
        )

    except BaseException:
        logger.error(
            "API application startup failed"
        )

        if database is not None:
            database.dispose()

        raise

    logger.info("API application startup completed")

    try:
        yield

    finally:
        app.state.resources = None

        database.dispose()

        logger.info(
            "API application shutdown completed"
        )