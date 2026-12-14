"""Export application REST API routers."""

from api.routers.health import router as health_router
from api.routers.metadata import router as metadata_router
from api.routers.prediction import router as prediction_router


__all__ = [
    "health_router",
    "metadata_router",
    "prediction_router",
]