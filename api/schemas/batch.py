"""Response contracts for CSV-based batch predictions."""

from typing import Annotated

from pydantic import Field, model_validator
from typing_extensions import Self

from api.schemas.prediction import (
    APIBaseModel,
    NonEmptyString,
    PredictionResponse,
)


PositiveCount = Annotated[
    int,
    Field(strict=True, gt=0),
]


class BatchPredictionResponse(APIBaseModel):
    """Represent a successfully processed prediction batch."""

    filename: NonEmptyString
    total_records: PositiveCount
    successful_predictions: PositiveCount

    predictions: Annotated[
        list[PredictionResponse],
        Field(min_length=1),
    ]

    @model_validator(mode="after")
    def validate_batch_counts(self) -> Self:
        """Verify batch counts and persisted identifiers."""

        if self.total_records != self.successful_predictions:
            raise ValueError(
                "All batch records must be successfully processed"
            )

        if self.successful_predictions != len(self.predictions):
            raise ValueError(
                "Prediction count does not match batch results"
            )

        prediction_ids = [
            prediction.prediction_id
            for prediction in self.predictions
        ]

        if len(prediction_ids) != len(set(prediction_ids)):
            raise ValueError(
                "Duplicate prediction identifiers"
            )

        return self