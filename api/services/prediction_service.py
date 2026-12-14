"""Customer churn and CLV prediction inference service."""

import logging
from collections.abc import Sequence
from datetime import date
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import ConfigDict, model_validator
from typing_extensions import Self

from api.model_registry import ModelRegistry
from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    APIBaseModel,
    BinaryClass,
    CustomerID,
    NonEmptyString,
    NumericValue,
    PredictionRequest,
    Probability,
    Threshold,
)
from src.utils.config import load_config


logger = logging.getLogger(__name__)


class PredictionInferenceError(RuntimeError):
    """Represent a model inference or output validation failure."""


class PredictionResult(APIBaseModel):
    """Represent a validated prediction before database persistence."""

    model_config = ConfigDict(frozen=True)

    customer_id: CustomerID
    prediction_date: date
    country: NonEmptyString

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
        """Ensure classification agrees with the selected threshold."""

        expected_class = int(
            self.churn_probability >= self.churn_threshold
        )

        if self.churn_class != expected_class:
            raise ValueError(
                "Churn class is inconsistent with threshold"
            )

        return self


def get_prediction_horizon() -> Literal[90]:
    """Validate the configured prediction horizon."""

    config = load_config()

    horizon = config["features"]["clv_window_days"]

    if type(horizon) is not int or horizon != 90:
        raise ValueError(
            "Configured prediction horizon must be 90 days"
        )

    return 90


def prepare_model_input(
    requests: Sequence[PredictionRequest],
) -> pd.DataFrame:
    """Construct an ordered model input frame."""

    if not requests:
        raise ValueError("At least one prediction request is required")

    records = []

    for request in requests:

        if not isinstance(request, PredictionRequest):
            raise TypeError("Expected PredictionRequest")

        validated = PredictionRequest.model_validate(
            request.model_dump()
        )

        records.append(
            validated.to_model_features()
        )

    frame = pd.DataFrame(
        records,
        columns=list(MODEL_FEATURE_COLUMNS),
    )

    return frame


def validate_churn_output(
    output: object,
    expected_rows: int,
) -> np.ndarray:
    """Validate binary classifier probability output."""

    probabilities = np.asarray(output)

    if probabilities.shape != (expected_rows, 2):
        raise PredictionInferenceError(
            "Unexpected churn probability output shape"
        )

    if probabilities.dtype.kind not in "fiu":
        raise PredictionInferenceError(
            "Churn probabilities must be numerical"
        )

    if not np.isfinite(probabilities).all():
        raise PredictionInferenceError(
            "Nonfinite churn probabilities"
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise PredictionInferenceError(
            "Churn probabilities outside valid range"
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        rtol=0.0,
        atol=1e-8,
    ):
        raise PredictionInferenceError(
            "Churn probabilities do not sum to one"
        )

    return probabilities[:, 1]


def validate_clv_output(
    output: object,
    expected_rows: int,
) -> np.ndarray:
    """Validate regression output while preserving signed values."""

    values = np.asarray(output)

    if values.shape != (expected_rows,):
        raise PredictionInferenceError(
            "Unexpected CLV output shape"
        )

    if values.dtype.kind not in "fiu":
        raise PredictionInferenceError(
            "CLV predictions must be numerical"
        )

    if not np.isfinite(values).all():
        raise PredictionInferenceError(
            "Nonfinite CLV predictions"
        )

    return values


class PredictionService:
    """Execute predictions using existing fitted serving pipelines."""

    def __init__(
        self,
        registry: ModelRegistry,
    ) -> None:
        """Initialize the service using a loaded model registry."""

        self._registry = registry
        self._horizon = get_prediction_horizon()

    def predict(
        self,
        request: PredictionRequest,
    ) -> PredictionResult:
        """Generate a prediction for one customer."""

        return self.predict_batch([request])[0]

    def predict_batch(
        self,
        requests: Sequence[PredictionRequest],
    ) -> list[PredictionResult]:
        """Generate ordered predictions using vectorized inference."""

        started = perf_counter()

        request_list = list(requests)

        features = prepare_model_input(request_list)

        row_count = len(request_list)

        metadata = self._registry.get_metadata()

        threshold = metadata.churn_model.threshold

        logger.info(
            "Prediction inference started: records=%d",
            row_count,
        )

        try:
            raw_probabilities = (
                self._registry.churn_pipeline.predict_proba(
                    features
                )
            )

            probabilities = validate_churn_output(
                raw_probabilities,
                row_count,
            )

            raw_clv = (
                self._registry.clv_pipeline.predict(
                    features
                )
            )

            clv_values = validate_clv_output(
                raw_clv,
                row_count,
            )

            results = []

            for index, request in enumerate(request_list):

                probability = float(probabilities[index])

                result = PredictionResult(
                    customer_id=request.customer_id,
                    prediction_date=request.prediction_date,
                    country=request.country,
                    prediction_horizon_days=self._horizon,
                    churn_probability=probability,
                    churn_threshold=threshold,
                    churn_class=int(probability >= threshold),
                    predicted_clv=float(clv_values[index]),
                    churn_model_name=(
                        metadata.churn_model.model_name
                    ),
                    churn_experiment_id=(
                        metadata.churn_model.experiment_id
                    ),
                    clv_model_name=(
                        metadata.clv_model.model_name
                    ),
                    clv_experiment_id=(
                        metadata.clv_model.experiment_id
                    ),
                )

                results.append(result)

        except PredictionInferenceError:
            logger.error("Prediction output validation failed")
            raise

        except Exception as exc:
            logger.error("Model inference execution failed")

            raise PredictionInferenceError(
                "Unable to generate customer predictions"
            ) from exc

        elapsed_ms = (
            perf_counter() - started
        ) * 1000

        logger.info(
            "Prediction inference completed: "
            "records=%d | duration_ms=%.3f",
            row_count,
            elapsed_ms,
        )

        return results