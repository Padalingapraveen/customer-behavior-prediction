"""Unit tests for batch prediction response contracts."""

from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from api.schemas.batch import BatchPredictionResponse
from api.schemas.prediction import PredictionResponse


def build_prediction(
    prediction_id: int,
    customer_id: int,
) -> PredictionResponse:
    """Build a valid persisted prediction."""

    return PredictionResponse(
        prediction_id=prediction_id,
        customer_id=customer_id,
        prediction_date=date(2011, 9, 1),
        prediction_horizon_days=90,
        churn_probability=0.75,
        churn_threshold=0.5,
        churn_class=1,
        predicted_clv=750.50,
        churn_model_name="lightgbm",
        churn_experiment_id="churn_experiment",
        clv_model_name="clv_regression",
        clv_experiment_id="clv_experiment",
    )


@pytest.fixture
def valid_batch() -> dict[str, Any]:
    """Return a valid two-customer batch."""

    return {
        "filename": "customers.csv",
        "total_records": 2,
        "successful_predictions": 2,
        "predictions": [
            build_prediction(1, 12347),
            build_prediction(2, 12348),
        ],
    }


def test_valid_batch(
    valid_batch: dict[str, Any],
) -> None:
    """Accept a complete prediction batch."""

    response = BatchPredictionResponse(**valid_batch)

    assert response.total_records == 2
    assert response.successful_predictions == 2
    assert len(response.predictions) == 2


def test_single_record_batch(
    valid_batch: dict[str, Any],
) -> None:
    """Accept a batch containing one customer."""

    valid_batch["total_records"] = 1
    valid_batch["successful_predictions"] = 1
    valid_batch["predictions"] = [
        build_prediction(1, 12347)
    ]

    response = BatchPredictionResponse(**valid_batch)

    assert response.total_records == 1


@pytest.mark.parametrize(
    "field",
    [
        "filename",
        "total_records",
        "successful_predictions",
        "predictions",
    ],
)
def test_missing_fields(
    valid_batch: dict[str, Any],
    field: str,
) -> None:
    """Reject missing required batch fields."""

    valid_batch.pop(field)

    with pytest.raises(ValidationError):
        BatchPredictionResponse(**valid_batch)


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", ""),
        ("filename", "   "),
        ("filename", None),
        ("total_records", 0),
        ("total_records", -1),
        ("total_records", True),
        ("total_records", "2"),
        ("successful_predictions", 0),
        ("successful_predictions", -1),
        ("successful_predictions", True),
        ("successful_predictions", "2"),
        ("predictions", []),
        ("predictions", None),
    ],
)
def test_invalid_fields(
    valid_batch: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Reject invalid batch response values."""

    valid_batch[field] = value

    with pytest.raises(ValidationError):
        BatchPredictionResponse(**valid_batch)


def test_partial_batch_rejected(
    valid_batch: dict[str, Any],
) -> None:
    """Reject a partially successful batch."""

    valid_batch["total_records"] = 3

    with pytest.raises(
        ValidationError,
        match="All batch records",
    ):
        BatchPredictionResponse(**valid_batch)


def test_inconsistent_prediction_count(
    valid_batch: dict[str, Any],
) -> None:
    """Reject inconsistent prediction result counts."""

    valid_batch["predictions"] = [
        build_prediction(1, 12347)
    ]

    with pytest.raises(
        ValidationError,
        match="Prediction count does not match",
    ):
        BatchPredictionResponse(**valid_batch)


def test_duplicate_prediction_ids(
    valid_batch: dict[str, Any],
) -> None:
    """Reject duplicate persisted prediction identifiers."""

    valid_batch["predictions"] = [
        build_prediction(1, 12347),
        build_prediction(1, 12348),
    ]

    with pytest.raises(
        ValidationError,
        match="Duplicate prediction identifiers",
    ):
        BatchPredictionResponse(**valid_batch)


def test_prediction_order_preserved(
    valid_batch: dict[str, Any],
) -> None:
    """Preserve prediction result ordering."""

    response = BatchPredictionResponse(**valid_batch)

    assert [
        item.customer_id
        for item in response.predictions
    ] == [12347, 12348]


def test_extra_field_rejected(
    valid_batch: dict[str, Any],
) -> None:
    """Reject unsupported response fields."""

    valid_batch["unexpected"] = True

    with pytest.raises(ValidationError):
        BatchPredictionResponse(**valid_batch)


def test_json_roundtrip(
    valid_batch: dict[str, Any],
) -> None:
    """Verify batch JSON serialization and restoration."""

    response = BatchPredictionResponse(**valid_batch)

    restored = BatchPredictionResponse.model_validate_json(
        response.model_dump_json()
    )

    assert restored == response