"""Health response contracts for the prediction API."""

from typing import Literal

from pydantic import model_validator
from typing_extensions import Self

from api.schemas.prediction import APIBaseModel


class HealthResponse(APIBaseModel):
    """Represent prediction service readiness."""

    status: Literal["healthy", "unhealthy"]

    database: Literal["connected", "unavailable"]

    churn_model: Literal["loaded", "unavailable"]

    clv_model: Literal["loaded", "unavailable"]

    @model_validator(mode="after")
    def validate_health_status(self) -> Self:
        """Ensure overall health matches component readiness."""

        ready = (
            self.database == "connected"
            and self.churn_model == "loaded"
            and self.clv_model == "loaded"
        )

        expected_status = (
            "healthy" if ready else "unhealthy"
        )

        if self.status != expected_status:
            raise ValueError(
                "Overall health does not match component status"
            )

        return self