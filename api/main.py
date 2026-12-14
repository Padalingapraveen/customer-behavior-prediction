"""FastAPI entry point for customer behavior prediction."""

from fastapi import FastAPI

from api.lifecycle import lifespan
from api.routers import (
    health_router,
    metadata_router,
    prediction_router,
)


def create_app() -> FastAPI:
    """Create and configure the customer prediction API."""

    application = FastAPI(
        title="Customer Behavior Prediction Platform",
        description=(
            "REST API for customer churn prediction, "
            "customer lifetime value estimation, "
            "model metadata and application readiness."
        ),
        version="1.0.0",
        lifespan=lifespan,
        debug=False,
    )

    application.include_router(health_router)
    application.include_router(metadata_router)
    application.include_router(prediction_router)

    return application


app = create_app()