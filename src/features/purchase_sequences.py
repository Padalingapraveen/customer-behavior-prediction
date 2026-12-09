"""Construct leakage-safe historical purchase sequences."""

import numpy as np
import pandas as pd

from src.features.product_categories import (
    category_names,
    classify_products,
)
from src.features.temporal import (
    historical_transactions,
    prediction_timestamp,
)
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


NUMERIC_FEATURES = [
    "purchase_amount",
    "purchase_gap_days",
    "days_before_cutoff",
]

REQUIRED_COLUMNS = [
    "customer_id",
    "invoice",
    "invoice_date",
    "description",
    "transaction_type",
    "transaction_value",
]

EVENT_COLUMNS = [
    "customer_id",
    "invoice",
    "purchase_date",
    "purchase_amount",
    "purchase_gap_days",
    "days_before_cutoff",
    "category",
]


def validate_max_sequence_length(
    max_length: int,
) -> None:
    """Validate the maximum permitted sequence length."""

    if (
        isinstance(max_length, bool)
        or not isinstance(max_length, int)
        or max_length < 1
    ):
        raise ValueError(
            "Maximum sequence length must be a positive integer."
        )


def build_purchase_events(
    transactions: pd.DataFrame,
    cutoff: str | pd.Timestamp,
) -> pd.DataFrame:
    """Aggregate historical purchase lines into invoice events."""

    missing = set(REQUIRED_COLUMNS) - set(
        transactions.columns
    )

    if missing:
        raise ValueError(
            f"Missing transaction columns: {sorted(missing)}"
        )

    prediction_date = prediction_timestamp(cutoff)

    historical = historical_transactions(
        transactions,
        prediction_date,
    )

    purchases = historical.loc[
        historical["transaction_type"].eq("purchase"),
        REQUIRED_COLUMNS,
    ].copy()

    if purchases.empty:
        raise ValueError(
            "No historical purchases are available."
        )

    required_non_null = [
        "customer_id",
        "invoice",
        "invoice_date",
        "transaction_value",
    ]

    if purchases[required_non_null].isna().any().any():
        raise ValueError(
            "Historical purchase keys or amounts contain missing values."
        )

    amounts = purchases[
        "transaction_value"
    ].to_numpy(dtype=float)

    if not np.isfinite(amounts).all():
        raise ValueError(
            "Purchase amounts must be finite."
        )

    if not (amounts > 0).all():
        raise ValueError(
            "Purchase amounts must be positive."
        )

    config = load_config()

    category_settings = config["features"]["categories"]

    purchases["category"] = classify_products(
        purchases["description"],
        category_settings,
    )

    keys = ["customer_id", "invoice"]

    events = (
        purchases.groupby(keys, as_index=False)
        .agg(
            purchase_date=("invoice_date", "min"),
            purchase_amount=("transaction_value", "sum"),
        )
    )

    category_totals = (
        purchases.groupby(
            [*keys, "category"],
            as_index=False,
        )["transaction_value"]
        .sum()
        .sort_values(
            [
                "customer_id",
                "invoice",
                "transaction_value",
                "category",
            ],
            ascending=[True, True, False, True],
        )
    )

    dominant = (
        category_totals
        .drop_duplicates(keys)
        [[*keys, "category"]]
    )

    events = events.merge(
        dominant,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    events = (
        events.sort_values(
            [
                "customer_id",
                "purchase_date",
                "invoice",
            ]
        )
        .reset_index(drop=True)
    )

    events["purchase_gap_days"] = (
        events.groupby("customer_id")["purchase_date"]
        .diff()
        .dt.total_seconds()
        .div(86400)
        .fillna(0.0)
    )

    events["days_before_cutoff"] = (
        prediction_date - events["purchase_date"]
    ).dt.total_seconds().div(86400)

    events = events[EVENT_COLUMNS]

    validate_purchase_events(
        events,
        prediction_date,
    )

    logger.info(
        "Purchase events generated | customers=%d | events=%d",
        events["customer_id"].nunique(),
        len(events),
    )

    return events


def validate_purchase_events(
    events: pd.DataFrame,
    cutoff: str | pd.Timestamp,
) -> None:
    """Validate event structure, ordering and temporal integrity."""

    missing = set(EVENT_COLUMNS) - set(events.columns)

    if missing:
        raise ValueError(
            f"Missing purchase event columns: {sorted(missing)}"
        )

    if events.empty:
        raise ValueError("Purchase events are empty.")

    if events[EVENT_COLUMNS].isna().any().any():
        raise ValueError(
            "Purchase events contain missing values."
        )

    if events.duplicated(
        ["customer_id", "invoice"]
    ).any():
        raise ValueError(
            "Duplicate customer purchase invoices detected."
        )

    prediction_date = prediction_timestamp(cutoff)

    dates = events["purchase_date"]

    if not pd.api.types.is_datetime64_any_dtype(dates):
        raise ValueError(
            "Purchase dates must be datetime values."
        )

    if dates.dt.tz is not None:
        raise ValueError(
            "Purchase dates must be timezone-naive."
        )

    if not dates.lt(prediction_date).all():
        raise ValueError(
            "Future purchase events detected."
        )

    numeric = events[NUMERIC_FEATURES].to_numpy(
        dtype=float
    )

    if not np.isfinite(numeric).all():
        raise ValueError(
            "Purchase features must be finite."
        )

    if not events["purchase_amount"].gt(0).all():
        raise ValueError(
            "Purchase amounts must be positive."
        )

    if not events["purchase_gap_days"].ge(0).all():
        raise ValueError(
            "Purchase gaps cannot be negative."
        )

    if not events["days_before_cutoff"].gt(0).all():
        raise ValueError(
            "Cutoff distances must be positive."
        )

    expected_distance = (
        prediction_date - dates
    ).dt.total_seconds().div(86400)

    if not np.allclose(
        events["days_before_cutoff"],
        expected_distance,
    ):
        raise ValueError(
            "Incorrect purchase cutoff distances."
        )

    expected_order = events.sort_values(
        ["customer_id", "purchase_date", "invoice"]
    )

    if not events.reset_index(drop=True).equals(
        expected_order.reset_index(drop=True)
    ):
        raise ValueError(
            "Purchase events are not chronologically ordered."
        )

    expected_gaps = (
        events.groupby("customer_id")["purchase_date"]
        .diff()
        .dt.total_seconds()
        .div(86400)
        .fillna(0.0)
    )

    if not np.allclose(
        events["purchase_gap_days"],
        expected_gaps,
    ):
        raise ValueError(
            "Incorrect historical purchase gaps."
        )

    config = load_config()

    allowed_categories = category_names(
        config["features"]["categories"]
    )

    if not events["category"].isin(
        allowed_categories
    ).all():
        raise ValueError(
            "Unknown purchase categories detected."
        )


def build_customer_sequences(
    events: pd.DataFrame,
    customer_ids: pd.Series,
    cutoff: str | pd.Timestamp,
    max_length: int | None = None,
) -> dict[int, pd.DataFrame]:
    """Return recent chronological events for requested customers."""

    if max_length is None:
        config = load_config()

        max_length = config["modeling"]["lstm"][
            "max_sequence_length"
        ]

    validate_max_sequence_length(max_length)

    validate_purchase_events(events, cutoff)

    if customer_ids.empty:
        raise ValueError(
            "Customer identifiers are empty."
        )

    if customer_ids.isna().any():
        raise ValueError(
            "Missing customer identifiers."
        )

    if customer_ids.duplicated().any():
        raise ValueError(
            "Duplicate requested customer identifiers."
        )

    selected = events.loc[
        events["customer_id"].isin(customer_ids)
    ]

    missing_customers = set(customer_ids) - set(
        selected["customer_id"]
    )

    if missing_customers:
        raise ValueError(
            "Requested customers have no purchase history: "
            f"{sorted(missing_customers)}"
        )

    sequences = {}

    for customer_id, group in selected.groupby(
        "customer_id",
        sort=False,
    ):
        sequences[int(customer_id)] = (
            group.tail(max_length)
            .reset_index(drop=True)
            .copy()
        )

    logger.info(
        "Customer sequences generated | customers=%d | "
        "max_length=%d",
        len(sequences),
        max_length,
    )

    return sequences