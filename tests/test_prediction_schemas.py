"""Unit tests for customer prediction API schemas."""

import json
from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    CustomerFeatures,
    PredictionRequest,
    PredictionResponse,
)


@pytest.fixture
def valid_features() -> dict[str, Any]:
    """Return valid historical customer features."""

    return {
        "recency_days": 30,
        "frequency": 6,
        "monetary_total": 3402.39,
        "monetary_average": 567.065,
        "historical_clv": 3402.39,
        "average_basket_size": 349.833333,
        "purchase_frequency_trend": -0.009091,
        "purchase_gap_variance": 133.231612,
        "return_rate": 0.0,
        "seasonal_concentration": 0.277778,
        "discount_sensitivity": 0.026672,
        "engagement_score": 80.803344,
        "affinity_seasonal": 0.018840,
        "affinity_toys_games": 0.013226,
        "affinity_bags_accessories": 0.112568,
        "affinity_kitchen_dining": 0.168000,
        "affinity_garden_outdoor": 0.013314,
        "affinity_home_decor": 0.230185,
        "affinity_gifts_stationery": 0.127146,
        "affinity_other": 0.316721,
        "country": "United Kingdom",
    }


@pytest.fixture
def valid_request(
    valid_features: dict[str, Any],
) -> dict[str, Any]:
    """Return a valid customer prediction request."""

    return {
        **valid_features,
        "customer_id": 12347,
        "prediction_date": date(2011, 9, 1),
    }


@pytest.fixture
def valid_response() -> dict[str, Any]:
    """Return a valid persisted prediction response."""

    return {
        "prediction_id": 1,
        "customer_id": 12347,
        "prediction_date": date(2011, 9, 1),
        "prediction_horizon_days": 90,
        "churn_probability": 0.75,
        "churn_threshold": 0.5,
        "churn_class": 1,
        "predicted_clv": 750.50,
        "churn_model_name": "lightgbm",
        "churn_experiment_id": (
            "eba34d01aebc441f937ec833131f505d"
        ),
        "clv_model_name": "clv_regression",
        "clv_experiment_id": (
            "31290876c6a74d0783d5a04a05d23cbb"
        ),
    }


def test_feature_count() -> None:
    """Verify the exact trained feature count."""

    assert len(MODEL_FEATURE_COLUMNS) == 21
    assert len(set(MODEL_FEATURE_COLUMNS)) == 21


def test_feature_schema_alignment() -> None:
    """Verify schema fields match trained predictor names."""

    assert tuple(
        CustomerFeatures.model_fields
    ) == MODEL_FEATURE_COLUMNS


def test_valid_features(
    valid_features: dict[str, Any],
) -> None:
    """Accept a valid historical feature record."""

    features = CustomerFeatures(**valid_features)

    assert features.frequency == 6
    assert features.country == "United Kingdom"


def test_valid_request(
    valid_request: dict[str, Any],
) -> None:
    """Accept a complete prediction request."""

    request = PredictionRequest(**valid_request)

    assert request.customer_id == 12347
    assert request.prediction_date == date(2011, 9, 1)


def test_model_feature_extraction(
    valid_request: dict[str, Any],
) -> None:
    """Exclude identifiers and preserve model feature order."""

    request = PredictionRequest(**valid_request)

    features = request.to_model_features()

    assert tuple(features) == MODEL_FEATURE_COLUMNS
    assert len(features) == 21

    assert "customer_id" not in features
    assert "prediction_date" not in features

    for name in MODEL_FEATURE_COLUMNS:
        assert features[name] == valid_request[name]


@pytest.mark.parametrize(
    "field",
    (*MODEL_FEATURE_COLUMNS, "customer_id", "prediction_date"),
)
def test_missing_required_fields(
    valid_request: dict[str, Any],
    field: str,
) -> None:
    """Reject every missing required request field."""

    valid_request.pop(field)

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request)


@pytest.mark.parametrize(
    "field",
    [
        "churn_label",
        "future_clv",
        "predicted_clv",
        "next_purchase_category",
        "unexpected_field",
    ],
)
def test_unexpected_fields(
    valid_request: dict[str, Any],
    field: str,
) -> None:
    """Reject target leakage and unsupported fields."""

    valid_request[field] = 1

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request)


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 12347.0, "12347", None, 2**63],
)
def test_invalid_customer_id(
    valid_request: dict[str, Any],
    value: Any,
) -> None:
    """Reject invalid customer identifiers."""

    valid_request["customer_id"] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request)


@pytest.mark.parametrize(
    "field,value",
    [
        ("recency_days", -1),
        ("recency_days", 1.5),
        ("recency_days", True),
        ("frequency", 0),
        ("frequency", -1),
        ("frequency", 2.5),
        ("frequency", "6"),
        ("monetary_total", -1.0),
        ("monetary_average", -1.0),
        ("average_basket_size", -1.0),
        ("purchase_gap_variance", -1.0),
        ("return_rate", -0.1),
        ("seasonal_concentration", -0.1),
        ("seasonal_concentration", 1.1),
        ("discount_sensitivity", -0.1),
        ("discount_sensitivity", 1.1),
        ("engagement_score", -1.0),
        ("engagement_score", 100.1),
        ("historical_clv", "100"),
        ("historical_clv", True),
        ("country", ""),
        ("country", "   "),
        ("country", 123),
        ("country", None),
    ],
)
def test_invalid_feature_values(
    valid_request: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Reject values outside the feature contract."""

    valid_request[field] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request)


@pytest.mark.parametrize(
    "field",
    [
        "affinity_seasonal",
        "affinity_toys_games",
        "affinity_bags_accessories",
        "affinity_kitchen_dining",
        "affinity_garden_outdoor",
        "affinity_home_decor",
        "affinity_gifts_stationery",
        "affinity_other",
    ],
)
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_invalid_affinity(
    valid_request: dict[str, Any],
    field: str,
    value: float,
) -> None:
    """Reject affinity values outside zero and one."""

    valid_request[field] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request)


@pytest.mark.parametrize(
    "field",
    MODEL_FEATURE_COLUMNS[:-1],
)
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_features(
    valid_request: dict[str, Any],
    field: str,
    value: float,
) -> None:
    """Reject NaN and infinity in every numerical feature."""

    valid_request[field] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request)


@pytest.mark.parametrize(
    "field,value",
    [
        ("historical_clv", -1663.06),
        ("purchase_frequency_trend", -3.0),
        ("return_rate", 2.761467889908257),
        ("recency_days", 1000),
        ("frequency", 500),
        ("monetary_total", 1000000.0),
        ("purchase_gap_variance", 0.0),
        ("engagement_score", 0.0),
        ("engagement_score", 100.0),
        ("seasonal_concentration", 1.0),
        ("discount_sensitivity", 0.0),
        ("affinity_other", 1.0),
    ],
)
def test_valid_feature_boundaries(
    valid_request: dict[str, Any],
    field: str,
    value: int | float,
) -> None:
    """Preserve legitimate signed and boundary values."""

    valid_request[field] = value

    request = PredictionRequest(**valid_request)

    assert getattr(request, field) == value


def test_unknown_country(
    valid_request: dict[str, Any],
) -> None:
    """Allow countries unseen during model training."""

    valid_request["country"] = "Unseen Country"

    request = PredictionRequest(**valid_request)

    assert request.country == "Unseen Country"


def test_country_whitespace(
    valid_request: dict[str, Any],
) -> None:
    """Normalize surrounding country whitespace."""

    valid_request["country"] = " United Kingdom "

    request = PredictionRequest(**valid_request)

    assert request.country == "United Kingdom"


def test_json_request(
    valid_request: dict[str, Any],
) -> None:
    """Accept an ISO date through JSON validation."""

    valid_request["prediction_date"] = "2011-09-01"

    request = PredictionRequest.model_validate_json(
        json.dumps(valid_request)
    )

    assert request.prediction_date == date(2011, 9, 1)


@pytest.mark.parametrize(
    "value",
    ["invalid", "2011-02-30", "01/09/2011", None],
)
def test_invalid_json_date(
    valid_request: dict[str, Any],
    value: Any,
) -> None:
    """Reject malformed JSON prediction dates."""

    valid_request["prediction_date"] = value

    with pytest.raises(ValidationError):
        PredictionRequest.model_validate_json(
            json.dumps(valid_request)
        )


def test_valid_response(
    valid_response: dict[str, Any],
) -> None:
    """Accept a consistent persisted prediction."""

    response = PredictionResponse(**valid_response)

    assert response.churn_class == 1
    assert response.prediction_horizon_days == 90


@pytest.mark.parametrize(
    "probability,expected_class",
    [
        (0.0, 0),
        (0.4999, 0),
        (0.5, 1),
        (0.5001, 1),
        (1.0, 1),
    ],
)
def test_probability_boundaries(
    valid_response: dict[str, Any],
    probability: float,
    expected_class: int,
) -> None:
    """Verify the exact classification boundary."""

    valid_response["churn_probability"] = probability
    valid_response["churn_class"] = expected_class

    response = PredictionResponse(**valid_response)

    assert response.churn_class == expected_class


@pytest.mark.parametrize(
    "field,value",
    [
        ("prediction_id", 0),
        ("customer_id", -1),
        ("prediction_horizon_days", 30),
        ("prediction_horizon_days", 0),
        ("churn_probability", -0.1),
        ("churn_probability", 1.1),
        ("churn_probability", float("nan")),
        ("churn_probability", float("inf")),
        ("churn_threshold", 0.0),
        ("churn_threshold", 1.0),
        ("churn_threshold", -0.1),
        ("churn_threshold", float("nan")),
        ("churn_class", -1),
        ("churn_class", 2),
        ("churn_class", True),
        ("predicted_clv", float("nan")),
        ("predicted_clv", float("inf")),
        ("predicted_clv", float("-inf")),
        ("churn_model_name", ""),
        ("churn_experiment_id", ""),
        ("clv_model_name", "   "),
        ("clv_experiment_id", None),
    ],
)
def test_invalid_response(
    valid_response: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Reject invalid prediction response fields."""

    valid_response[field] = value

    with pytest.raises(ValidationError):
        PredictionResponse(**valid_response)


@pytest.mark.parametrize(
    "probability,classification",
    [
        (0.75, 0),
        (0.25, 1),
        (0.5, 0),
    ],
)
def test_inconsistent_classification(
    valid_response: dict[str, Any],
    probability: float,
    classification: int,
) -> None:
    """Reject classification inconsistent with threshold."""

    valid_response["churn_probability"] = probability
    valid_response["churn_class"] = classification

    with pytest.raises(
        ValidationError,
        match="Churn class is inconsistent",
    ):
        PredictionResponse(**valid_response)


def test_negative_predicted_clv(
    valid_response: dict[str, Any],
) -> None:
    """Preserve legitimate negative CLV predictions."""

    valid_response["predicted_clv"] = -468.32

    response = PredictionResponse(**valid_response)

    assert response.predicted_clv == -468.32


def test_response_serialization(
    valid_response: dict[str, Any],
) -> None:
    """Verify JSON response serialization and restoration."""

    response = PredictionResponse(**valid_response)

    payload = response.model_dump_json()

    restored = PredictionResponse.model_validate_json(
        payload
    )

    assert restored == response

    assert (
        json.loads(payload)["prediction_date"]
        == "2011-09-01"
    )


def test_invalid_assignment(
    valid_request: dict[str, Any],
) -> None:
    """Reject invalid modifications after validation."""

    request = PredictionRequest(**valid_request)

    with pytest.raises(ValidationError):
        request.frequency = 0