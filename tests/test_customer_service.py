"""Unit tests for read-only customer search and model provenance."""

from datetime import date
from unittest.mock import MagicMock

import pandas as pd
import pytest

from frontend.customer_service import parse_customer_id, search_customer
from frontend.data_service import DashboardDataError


@pytest.fixture
def snapshot() -> pd.DataFrame:
    """Return a single scored customer with a full dashboard profile."""
    return pd.DataFrame([{
        "customer_id": 14096, "country": "United Kingdom", "cluster_id": 3,
        "segment_name": "Dormant Low-Value Customers", "prediction_id": 1,
        "prediction_date": date(2011, 9, 1), "prediction_horizon_days": 90,
        "churn_probability": 0.565, "churn_threshold": 0.5,
        "churn_class": 1, "predicted_clv": 19232.26, "value_tier": "High Value",
        "churn_model_name": "lightgbm", "clv_model_name": "clv_regression",
    }])


def make_database(identity: dict | None, provenance: dict | None = None) -> tuple:
    """Mock the read-only database transaction and query results."""
    database = MagicMock()
    connection = database.engine.begin.return_value.__enter__.return_value
    customer_result = MagicMock()
    customer_result.mappings.return_value.one_or_none.return_value = identity
    prediction_result = MagicMock()
    prediction_result.mappings.return_value.one_or_none.return_value = provenance
    connection.execute.side_effect = [MagicMock(), customer_result, prediction_result]
    return database, connection


@pytest.fixture
def provenance() -> dict:
    """Return the stored model identifiers for the sample prediction."""
    return {
        "customer_id": 14096, "prediction_date": date(2011, 9, 1),
        "churn_model_name": "lightgbm", "clv_model_name": "clv_regression",
        "churn_experiment_id": "churn-experiment", "clv_experiment_id": "clv-experiment",
    }


@pytest.mark.parametrize("value,expected", [("14096", 14096), (" 1 ", 1),
    ("9223372036854775807", 9223372036854775807)])
def test_parse_valid(value: str, expected: int) -> None:
    """Accept valid positive decimal IDs."""
    assert parse_customer_id(value) == expected


@pytest.mark.parametrize("value", ["", "0", "-1", "1.2", "1e3", "abc", "1 OR 1=1",
    "9223372036854775808", "1" * 20, "１２", None, True])
def test_parse_invalid(value: str) -> None:
    """Reject malformed and out-of-range IDs."""
    with pytest.raises(ValueError):
        parse_customer_id(value)


def test_scored(snapshot: pd.DataFrame, provenance: dict) -> None:
    """Preserve snapshot values and retrieve exact experiment identifiers."""
    database, connection = make_database({"country": "United Kingdom"}, provenance)
    before = snapshot.copy(deep=True)
    result = search_customer(database, snapshot, 14096)
    assert result.status == "scored"
    assert result.profile is not None
    assert result.profile["value_tier"] == "High Value"
    assert result.profile["churn_experiment_id"] == "churn-experiment"
    assert result.profile["clv_experiment_id"] == "clv-experiment"
    assert str(connection.execute.call_args_list[0].args[0]) == "SET TRANSACTION READ ONLY"
    assert connection.execute.call_args_list[2].args[1] == {
        "prediction_id": 1, "customer_id": 14096,
    }
    pd.testing.assert_frame_equal(snapshot, before)


def test_unscored(snapshot: pd.DataFrame) -> None:
    """Distinguish a known customer without a snapshot prediction."""
    database, _ = make_database({"country": "France"})
    result = search_customer(database, snapshot, 2)
    assert result.status == "unscored"
    assert result.country == "France"
    assert result.profile is None


def test_not_found(snapshot: pd.DataFrame) -> None:
    """Return a distinct status for an unknown customer."""
    database, _ = make_database(None)
    assert search_customer(database, snapshot, 2).status == "not_found"


@pytest.mark.parametrize("field,value", [
    ("churn_model_name", "other"), ("clv_model_name", "other"),
    ("prediction_date", date(2011, 9, 2)), ("churn_experiment_id", ""),
    ("clv_experiment_id", None),
])
def test_provenance_mismatch(snapshot: pd.DataFrame, provenance: dict,
                             field: str, value: object) -> None:
    """Reject inconsistent stored prediction identity."""
    provenance[field] = value
    database, _ = make_database({"country": "United Kingdom"}, provenance)
    with pytest.raises(DashboardDataError):
        search_customer(database, snapshot, 14096)


def test_missing_prediction(snapshot: pd.DataFrame) -> None:
    """Reject stale predictions missing from PostgreSQL."""
    database, _ = make_database({"country": "United Kingdom"})
    with pytest.raises(DashboardDataError):
        search_customer(database, snapshot, 14096)


def test_duplicate_snapshot(snapshot: pd.DataFrame) -> None:
    """Reject ambiguous snapshot rows before querying."""
    database, _ = make_database(None)
    with pytest.raises(DashboardDataError):
        search_customer(database, pd.concat([snapshot, snapshot]), 14096)
    database.engine.begin.assert_not_called()


def test_database_failure(snapshot: pd.DataFrame) -> None:
    """Wrap database failures in the existing dashboard exception type."""
    database, connection = make_database(None)
    connection.execute.side_effect = RuntimeError("connection failed")
    with pytest.raises(DashboardDataError, match="Unable to retrieve"):
        search_customer(database, snapshot, 14096)
