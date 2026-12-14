"""Expose selected serving model metadata."""

from fastapi import APIRouter

from api.dependencies import RegistryDependency
from api.schemas.metadata import ModelMetadataResponse


router = APIRouter(
    prefix="/models",
    tags=["Models"],
)


@router.get(
    "/metadata",
    response_model=ModelMetadataResponse,
    responses={
        503: {
            "description": "Model resources unavailable",
        },
    },
)
def get_model_metadata(
    registry: RegistryDependency,
) -> ModelMetadataResponse:
    """Return selected model metrics and provenance."""

    return registry.get_metadata()