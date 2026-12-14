"""Unit tests for prediction service health contracts."""

from typing import Any

import pytest
from pydantic import ValidationError

from api.schemas.health import HealthResponse


@pytest.fixture
def healthy_response() -> dict[str, Any]:
    """Return a fully operational service response."""

    return {
        "status": "healthy",
        "database": "connected",
        "churn_model": "loaded",
        "clv_model": "loaded",
    }


def test_healthy_service(
    healthy_response: dict[str, Any],
) -> None:
    """Accept a fully operational prediction service."""

    response = HealthResponse(**healthy_response)

    assert response.status == "healthy"


@pytest.mark.parametrize(
    "database",
    ["connected", "unavailable"],
)
@pytest.mark.parametrize(
    "churn_model",
    ["loaded", "unavailable"],
)
@pytest.mark.parametrize(
    "clv_model",
    ["loaded", "unavailable"],
)
def test_component_combinations(
    database: str,
    churn_model: str,
    clv_model: str,
) -> None:
    """Verify every possible component readiness combination."""

    ready = (
        database == "connected"
        and churn_model == "loaded"
        and clv_model == "loaded"
    )

    expected = (
        "healthy" if ready else "unhealthy"
    )

    response = HealthResponse(
        status=expected,
        database=database,
        churn_model=churn_model,
        clv_model=clv_model,
    )

    assert response.status == expected


@pytest.mark.parametrize(
    "component",
    [
        "database",
        "churn_model",
        "clv_model",
    ],
)
def test_false_healthy_status(
    healthy_response: dict[str, Any],
    component: str,
) -> None:
    """Reject healthy status when a component is unavailable."""

    healthy_response[component] = "unavailable"

    with pytest.raises(
        ValidationError,
        match="Overall health does not match",
    ):
        HealthResponse(**healthy_response)


def test_false_unhealthy_status(
    healthy_response: dict[str, Any],
) -> None:
    """Reject unhealthy status when all components are ready."""

    healthy_response["status"] = "unhealthy"

    with pytest.raises(
        ValidationError,
        match="Overall health does not match",
    ):
        HealthResponse(**healthy_response)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "unknown"),
        ("status", None),
        ("database", "loaded"),
        ("database", True),
        ("churn_model", "connected"),
        ("clv_model", "connected"),
        ("clv_model", None),
    ],
)
def test_invalid_component_status(
    healthy_response: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Reject unsupported health status values."""

    healthy_response[field] = value

    with pytest.raises(ValidationError):
        HealthResponse(**healthy_response)


@pytest.mark.parametrize(
    "field",
    [
        "status",
        "database",
        "churn_model",
        "clv_model",
    ],
)
def test_missing_health_fields(
    healthy_response: dict[str, Any],
    field: str,
) -> None:
    """Reject incomplete health responses."""

    healthy_response.pop(field)

    with pytest.raises(ValidationError):
        HealthResponse(**healthy_response)


def test_extra_health_field(
    healthy_response: dict[str, Any],
) -> None:
    """Reject unsupported health response fields."""

    healthy_response["unexpected"] = True

    with pytest.raises(ValidationError):
        HealthResponse(**healthy_response)


def test_health_json_roundtrip(
    healthy_response: dict[str, Any],
) -> None:
    """Verify health response serialization."""

    response = HealthResponse(**healthy_response)

    restored = HealthResponse.model_validate_json(
        response.model_dump_json()
    )

    assert restored == response