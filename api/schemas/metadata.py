"""Metadata contracts for selected machine learning models."""

from typing import Annotated, Literal

from pydantic import Field, model_validator
from typing_extensions import Self

from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    APIBaseModel,
    NonEmptyString,
    NonNegativeNumber,
    NumericValue,
    PositiveInteger,
    Probability,
    Threshold,
)


RSquared = Annotated[NumericValue, Field(le=1.0)]


class ClassificationMetrics(APIBaseModel):
    """Represent classifier validation metrics."""

    accuracy: Probability
    precision: Probability
    recall: Probability
    f1_score: Probability
    roc_auc: Probability
    specificity: Probability


class RegressionMetrics(APIBaseModel):
    """Represent regression validation metrics."""

    mae: NonNegativeNumber
    rmse: NonNegativeNumber
    r2: RSquared


class ClassifierMetadata(APIBaseModel):
    """Describe the selected churn classifier."""

    model_name: NonEmptyString
    experiment_id: NonEmptyString
    artifact_filename: NonEmptyString

    selection_status: Literal["provisional"]
    evaluation_partition: Literal["validation"]

    threshold: Threshold
    validation_customers: PositiveInteger

    metrics: ClassificationMetrics

    cv_roc_auc_mean: Probability
    cv_roc_auc_std: NonNegativeNumber

    validation_targets_met: bool
    cv_target_met: bool


class RegressorMetadata(APIBaseModel):
    """Describe the selected CLV regressor."""

    model_name: NonEmptyString
    algorithm: NonEmptyString
    experiment_id: NonEmptyString
    artifact_filename: NonEmptyString

    selection_status: Literal["provisional"]
    evaluation_partition: Literal["validation"]

    validation_customers: PositiveInteger

    metrics: RegressionMetrics

    cv_r2_mean: RSquared
    cv_r2_std: NonNegativeNumber

    validation_targets_met: bool
    cv_target_met: bool


class ModelMetadataResponse(APIBaseModel):
    """Represent the currently selected serving models."""

    churn_model: ClassifierMetadata
    clv_model: RegressorMetadata

    feature_count: PositiveInteger

    feature_names: Annotated[
        list[NonEmptyString],
        Field(min_length=1),
    ]

    independent_test_evaluated: Literal[False]

    limitations: Annotated[
        list[NonEmptyString],
        Field(min_length=1),
    ]

    @model_validator(mode="after")
    def validate_feature_contract(self) -> Self:
        """Verify metadata matches the serving feature contract."""

        if self.feature_count != len(self.feature_names):
            raise ValueError(
                "Feature count does not match feature names"
            )

        if tuple(self.feature_names) != MODEL_FEATURE_COLUMNS:
            raise ValueError(
                "Metadata features do not match model contract"
            )

        return self
