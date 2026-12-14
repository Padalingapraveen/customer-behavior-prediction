"""Request and response contracts for customer predictions."""

from datetime import date
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)
from typing_extensions import Self


MODEL_FEATURE_COLUMNS = (
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_average",
    "historical_clv",
    "average_basket_size",
    "purchase_frequency_trend",
    "purchase_gap_variance",
    "return_rate",
    "seasonal_concentration",
    "discount_sensitivity",
    "engagement_score",
    "affinity_seasonal",
    "affinity_toys_games",
    "affinity_bags_accessories",
    "affinity_kitchen_dining",
    "affinity_garden_outdoor",
    "affinity_home_decor",
    "affinity_gifts_stationery",
    "affinity_other",
    "country",
)


PositiveInteger = Annotated[
    int,
    Field(strict=True, gt=0),
]

CustomerID = Annotated[
    int,
    Field(strict=True, gt=0, le=9223372036854775807),
]

NonNegativeInteger = Annotated[
    int,
    Field(strict=True, ge=0),
]

NumericValue = Annotated[
    FiniteFloat,
    Field(strict=True),
]

NonNegativeNumber = Annotated[
    FiniteFloat,
    Field(strict=True, ge=0),
]

Probability = Annotated[
    FiniteFloat,
    Field(strict=True, ge=0, le=1),
]

Threshold = Annotated[
    FiniteFloat,
    Field(strict=True, gt=0, lt=1),
]

EngagementScore = Annotated[
    FiniteFloat,
    Field(strict=True, ge=0, le=100),
]

NonEmptyString = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
    ),
]

BinaryClass = Annotated[
    int,
    Field(strict=True, ge=0, le=1),
]


class APIBaseModel(BaseModel):
    """Provide common strict API validation settings."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        validate_assignment=True,
        strict=True,
    )


class CustomerFeatures(APIBaseModel):
    """Represent historical predictors expected by trained models."""

    recency_days: NonNegativeInteger
    frequency: PositiveInteger

    monetary_total: NonNegativeNumber
    monetary_average: NonNegativeNumber
    historical_clv: NumericValue

    average_basket_size: NonNegativeNumber
    purchase_frequency_trend: NumericValue
    purchase_gap_variance: NonNegativeNumber

    return_rate: NonNegativeNumber
    seasonal_concentration: Probability
    discount_sensitivity: Probability
    engagement_score: EngagementScore

    affinity_seasonal: Probability
    affinity_toys_games: Probability
    affinity_bags_accessories: Probability
    affinity_kitchen_dining: Probability
    affinity_garden_outdoor: Probability
    affinity_home_decor: Probability
    affinity_gifts_stationery: Probability
    affinity_other: Probability

    country: NonEmptyString

    def to_model_features(
        self,
    ) -> dict[str, int | float | str]:
        """Return predictors in the trained model's exact order."""

        values = self.model_dump()

        return {
            column: values[column]
            for column in MODEL_FEATURE_COLUMNS
        }


class PredictionRequest(CustomerFeatures):
    """Represent a validated customer prediction request."""

    customer_id: CustomerID
    prediction_date: date

    @field_validator("prediction_date", mode="before")
    @classmethod
    def validate_prediction_date(
        cls,
        value: object,
    ) -> date:
        """Accept native dates and canonical ISO calendar dates."""

        if type(value) is date:
            return value

        if not isinstance(value, str):
            raise ValueError(
                "Prediction date must be a date or "
                "an ISO string in YYYY-MM-DD format"
            )

        try:
            parsed_date = date.fromisoformat(value)

        except ValueError:
            raise ValueError(
                "Prediction date must be a valid "
                "ISO calendar date in YYYY-MM-DD format"
            ) from None

        if parsed_date.isoformat() != value:
            raise ValueError(
                "Prediction date must use YYYY-MM-DD format"
            )

        return parsed_date


class PredictionResponse(APIBaseModel):
    """Represent a successfully persisted customer prediction."""

    prediction_id: CustomerID
    customer_id: CustomerID
    prediction_date: date

    prediction_horizon_days: Literal[90]

    churn_probability: Probability
    churn_threshold: Threshold
    churn_class: BinaryClass

    predicted_clv: NumericValue

    churn_model_name: NonEmptyString
    churn_experiment_id: NonEmptyString

    clv_model_name: NonEmptyString
    clv_experiment_id: NonEmptyString

    @model_validator(mode="after")
    def validate_classification(self) -> Self:
        """Ensure the churn class agrees with its threshold."""

        expected_class = int(
            self.churn_probability >= self.churn_threshold
        )

        if self.churn_class != expected_class:
            raise ValueError(
                "Churn class is inconsistent with "
                "probability and classification threshold"
            )

        return self