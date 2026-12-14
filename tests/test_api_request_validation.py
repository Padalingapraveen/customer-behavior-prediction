"""Verify strict prediction request validation through HTTP."""

import json
from datetime import date, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    PredictionRequest,
)


@pytest.fixture
def payload() -> dict[str, Any]:
    """Return a valid synthetic prediction request."""

    return {
        "customer_id": 12347,
        "prediction_date": "2011-09-01",
        "recency_days": 30,
        "frequency": 12,
        "monetary_total": 1500.0,
        "monetary_average": 125.0,
        "historical_clv": 1400.0,
        "average_basket_size": 8.0,
        "purchase_frequency_trend": 0.1,
        "purchase_gap_variance": 25.0,
        "return_rate": 0.02,
        "seasonal_concentration": 0.35,
        "discount_sensitivity": 0.15,
        "engagement_score": 70.0,
        "affinity_seasonal": 0.1,
        "affinity_toys_games": 0.1,
        "affinity_bags_accessories": 0.1,
        "affinity_kitchen_dining": 0.2,
        "affinity_garden_outdoor": 0.05,
        "affinity_home_decor": 0.25,
        "affinity_gifts_stationery": 0.1,
        "affinity_other": 0.1,
        "country": "United Kingdom",
    }


@pytest.fixture
def client() -> TestClient:
    """Create an isolated application for request validation."""

    app = FastAPI()

    @app.post("/validate", response_model=PredictionRequest)
    def validate_request(
        request: PredictionRequest,
    ) -> PredictionRequest:
        """Return the validated request without side effects."""

        return request

    return TestClient(app)


def test_parsed_json_date(
    payload: dict[str, Any],
) -> None:
    """Accept a canonical date from a parsed JSON dictionary."""

    result = PredictionRequest.model_validate(payload)

    assert result.prediction_date == date(2011, 9, 1)
    assert type(result.prediction_date) is date


def test_raw_json_date(
    payload: dict[str, Any],
) -> None:
    """Preserve raw JSON validation compatibility."""

    result = PredictionRequest.model_validate_json(
        json.dumps(payload)
    )

    assert result.prediction_date == date(2011, 9, 1)


def test_native_date(
    payload: dict[str, Any],
) -> None:
    """Preserve native Python date compatibility."""

    payload["prediction_date"] = date(2011, 9, 1)

    result = PredictionRequest.model_validate(payload)

    assert type(result.prediction_date) is date
    assert result.prediction_date == date(2011, 9, 1)


@pytest.mark.parametrize(
    "value",
    [
        "2011-09-01",
        "2024-02-29",
        "2000-01-01",
        "0001-01-01",
        "9999-12-31",
    ],
)
def test_valid_iso_dates(
    payload: dict[str, Any],
    value: str,
) -> None:
    """Accept correctly formatted valid calendar dates."""

    payload["prediction_date"] = value

    result = PredictionRequest.model_validate(payload)

    assert result.prediction_date.isoformat() == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "invalid",
        "2011-13-01",
        "2011-00-01",
        "2011-09-31",
        "2023-02-29",
        "2011-9-1",
        "01-09-2011",
        "2011/09/01",
        "20110901",
        "2011-W35-4",
        " 2011-09-01",
        "2011-09-01 ",
        "2011-09-01T00:00:00",
        "2011-09-01T00:00:00Z",
        1314835200,
        1314835200.0,
        True,
        False,
        None,
        [],
        {},
        datetime(2011, 9, 1),
    ],
)
def test_invalid_dates(
    payload: dict[str, Any],
    value: object,
) -> None:
    """Reject invalid dates and unsupported input types."""

    payload["prediction_date"] = value

    with pytest.raises(ValidationError) as error:
        PredictionRequest.model_validate(payload)

    assert any(
        item["loc"] == ("prediction_date",)
        for item in error.value.errors()
    )


def test_valid_http_request(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    """Accept a real JSON request through FastAPI."""

    response = client.post(
        "/validate",
        json=payload,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["customer_id"] == 12347
    assert body["prediction_date"] == "2011-09-01"
    assert body == payload


@pytest.mark.parametrize(
    "value",
    [
        "",
        "invalid",
        "2023-02-29",
        "2011-13-01",
        "20110901",
        "2011/09/01",
        "2011-09-01T00:00:00",
        1314835200,
        True,
        None,
        [],
        {},
    ],
)
def test_invalid_http_dates(
    client: TestClient,
    payload: dict[str, Any],
    value: object,
) -> None:
    """Return HTTP 422 for invalid request dates."""

    payload["prediction_date"] = value

    response = client.post(
        "/validate",
        json=payload,
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", "prediction_date"]
        for error in response.json()["detail"]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_id", "12347"),
        ("customer_id", True),
        ("customer_id", 0),
        ("frequency", "12"),
        ("frequency", 12.5),
        ("frequency", 0),
        ("recency_days", -1),
        ("monetary_total", "1500.0"),
        ("monetary_total", -1.0),
        ("engagement_score", 101.0),
        ("engagement_score", "70.0"),
        ("affinity_other", 1.1),
        ("seasonal_concentration", -0.1),
        ("country", ""),
        ("country", 123),
    ],
)
def test_other_fields_remain_strict(
    client: TestClient,
    payload: dict[str, Any],
    field: str,
    value: object,
) -> None:
    """Ensure date conversion does not weaken feature validation."""

    payload[field] = value

    response = client.post(
        "/validate",
        json=payload,
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", field]
        for error in response.json()["detail"]
    )


def test_missing_date(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    """Reject requests without a prediction date."""

    payload.pop("prediction_date")

    response = client.post(
        "/validate",
        json=payload,
    )

    assert response.status_code == 422


def test_missing_feature(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    """Reject incomplete model input."""

    payload.pop("frequency")

    response = client.post(
        "/validate",
        json=payload,
    )

    assert response.status_code == 422


def test_extra_target_rejected(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    """Prevent target variables from entering prediction requests."""

    payload["churn_label"] = 1

    response = client.post(
        "/validate",
        json=payload,
    )

    assert response.status_code == 422


def test_feature_order_preserved(
    payload: dict[str, Any],
) -> None:
    """Verify date conversion does not alter model input ordering."""

    result = PredictionRequest.model_validate(payload)

    features = result.to_model_features()

    assert tuple(features) == MODEL_FEATURE_COLUMNS
    assert len(features) == 21

    assert "customer_id" not in features
    assert "prediction_date" not in features


def test_python_serialization(
    payload: dict[str, Any],
) -> None:
    """Preserve native dates during internal serialization."""

    result = PredictionRequest.model_validate(payload)

    dumped = result.model_dump()

    assert type(dumped["prediction_date"]) is date

    restored = PredictionRequest.model_validate(dumped)

    assert restored == result


def test_json_serialization(
    payload: dict[str, Any],
) -> None:
    """Serialize dates as canonical ISO strings."""

    result = PredictionRequest.model_validate(payload)

    dumped = result.model_dump(mode="json")

    assert dumped["prediction_date"] == "2011-09-01"

    restored = PredictionRequest.model_validate(dumped)

    assert restored == result


def test_date_assignment(
    payload: dict[str, Any],
) -> None:
    """Preserve assignment validation for valid date strings."""

    result = PredictionRequest.model_validate(payload)

    result.prediction_date = "2011-10-01"

    assert result.prediction_date == date(2011, 10, 1)


def test_invalid_date_assignment(
    payload: dict[str, Any],
) -> None:
    """Reject invalid date assignments."""

    result = PredictionRequest.model_validate(payload)

    with pytest.raises(ValidationError):
        result.prediction_date = "invalid"

    assert result.prediction_date == date(2011, 9, 1)


def test_openapi_date_format(
    client: TestClient,
) -> None:
    """Verify the HTTP schema documents an ISO date string."""

    response = client.get("/openapi.json")

    assert response.status_code == 200

    document = response.json()

    schema = document["components"]["schemas"][
        "PredictionRequest"
    ]

    date_schema = schema["properties"]["prediction_date"]

    assert date_schema["type"] == "string"
    assert date_schema["format"] == "date"

    assert "prediction_date" in schema["required"]