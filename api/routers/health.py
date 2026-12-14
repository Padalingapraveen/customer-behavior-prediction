"""Expose application readiness information."""

from fastapi import APIRouter, Request, Response

from api.lifecycle import ApplicationResources
from api.schemas.health import HealthResponse


router = APIRouter(
    tags=["Health"],
)


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        503: {
            "model": HealthResponse,
            "description": "Application unavailable",
        },
    },
)
def get_health(
    request: Request,
    response: Response,
) -> HealthResponse:
    """Report database connectivity and model readiness."""

    resources = getattr(
        request.app.state,
        "resources",
        None,
    )

    if not isinstance(
        resources,
        ApplicationResources,
    ):
        response.status_code = 503

        return HealthResponse(
            status="unhealthy",
            database="unavailable",
            churn_model="unavailable",
            clv_model="unavailable",
        )

    database_ready = resources.database.check_health()

    churn_ready = (
        resources.registry.churn_pipeline is not None
    )

    clv_ready = (
        resources.registry.clv_pipeline is not None
    )

    healthy = (
        database_ready
        and churn_ready
        and clv_ready
    )

    if not healthy:
        response.status_code = 503

    return HealthResponse(
        status="healthy" if healthy else "unhealthy",
        database=(
            "connected"
            if database_ready
            else "unavailable"
        ),
        churn_model=(
            "loaded"
            if churn_ready
            else "unavailable"
        ),
        clv_model=(
            "loaded"
            if clv_ready
            else "unavailable"
        ),
    )