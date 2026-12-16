"""Read-only individual customer lookup for the analytics dashboard."""

import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from sqlalchemy import text

from api.database import DatabaseManager
from frontend.data_service import DashboardDataError


logger = logging.getLogger(__name__)

MAX_CUSTOMER_ID = 9223372036854775807

CUSTOMER_IDENTITY_QUERY = """
SELECT customer_id, country
FROM public.customers
WHERE customer_id = :customer_id
"""

PREDICTION_IDENTITY_QUERY = """
SELECT customer_id, prediction_date, churn_model_name,
       churn_experiment_id, clv_model_name, clv_experiment_id
FROM public.predictions
WHERE prediction_id = :prediction_id
  AND customer_id = :customer_id
"""


@dataclass(frozen=True)
class CustomerSearchResult:
    """Represent lookup status and an optional stored prediction profile."""

    customer_id: int
    status: Literal["scored", "unscored", "not_found"]
    country: str | None = None
    profile: dict[str, Any] | None = None


def parse_customer_id(value: str) -> int:
    """Parse a positive, signed-bigint-compatible decimal identifier."""
    if not isinstance(value, str):
        raise ValueError("Enter a valid customer ID")
    cleaned = value.strip()
    if not re.fullmatch(r"[0-9]{1,19}", cleaned):
        raise ValueError("Enter a valid positive integer customer ID")
    customer_id = int(cleaned)
    if not 0 < customer_id <= MAX_CUSTOMER_ID:
        raise ValueError("Customer ID is outside the valid range")
    return customer_id


def search_customer(
    database: DatabaseManager,
    customers: pd.DataFrame,
    customer_id: int,
) -> CustomerSearchResult:
    """Find a customer in the unfiltered snapshot and verify provenance.

    A known customer missing from the supplied snapshot is unscored for
    that snapshot, not necessarily for every historical prediction date.
    """
    if type(customer_id) is not int or not 0 < customer_id <= MAX_CUSTOMER_ID:
        raise ValueError("Invalid customer ID")

    required = {
        "customer_id", "country", "cluster_id", "segment_name",
        "prediction_id", "prediction_date", "prediction_horizon_days",
        "churn_probability", "churn_threshold", "churn_class",
        "predicted_clv", "value_tier", "churn_model_name", "clv_model_name",
    }
    if not required.issubset(customers.columns):
        raise DashboardDataError("Customer snapshot is missing profile columns")

    matching = customers.loc[customers["customer_id"].eq(customer_id)]
    if len(matching) > 1:
        raise DashboardDataError("Duplicate customer in snapshot")

    try:
        with database.engine.begin() as connection:
            connection.execute(text("SET TRANSACTION READ ONLY"))
            identity = connection.execute(
                text(CUSTOMER_IDENTITY_QUERY),
                {"customer_id": customer_id},
            ).mappings().one_or_none()

            if identity is None:
                if not matching.empty:
                    raise DashboardDataError("Snapshot customer no longer exists")
                return CustomerSearchResult(customer_id, "not_found")

            country = str(identity["country"])
            if matching.empty:
                return CustomerSearchResult(customer_id, "unscored", country)

            profile = matching.iloc[0].to_dict()
            provenance = connection.execute(
                text(PREDICTION_IDENTITY_QUERY),
                {
                    "prediction_id": int(profile["prediction_id"]),
                    "customer_id": customer_id,
                },
            ).mappings().one_or_none()

            if provenance is None:
                raise DashboardDataError("Stored prediction is unavailable")
            if country != profile["country"]:
                raise DashboardDataError("Customer country does not match snapshot")
            for name in ("churn_model_name", "clv_model_name"):
                if provenance[name] != profile[name]:
                    raise DashboardDataError("Stored model identity mismatch")
            if pd.Timestamp(provenance["prediction_date"]) != pd.Timestamp(
                profile["prediction_date"]
            ):
                raise DashboardDataError("Stored prediction date mismatch")
            for name in ("churn_experiment_id", "clv_experiment_id"):
                value = provenance[name]
                if not isinstance(value, str) or not value.strip():
                    raise DashboardDataError("Missing model experiment identity")
                profile[name] = value

        return CustomerSearchResult(customer_id, "scored", country, profile)

    except DashboardDataError:
        raise
    except Exception as exc:
        logger.exception("Unable to retrieve individual customer profile")
        raise DashboardDataError("Unable to retrieve customer profile") from exc
