"""Read-only PostgreSQL data services for the Streamlit dashboard."""

import logging
from datetime import date
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from api.database import DatabaseManager


logger = logging.getLogger(__name__)


CUSTOMER_QUERY = """
WITH ranked_predictions AS (
    SELECT
        p.*,
        ROW_NUMBER() OVER (
            PARTITION BY
                p.customer_id,
                p.prediction_date
            ORDER BY
                p.created_at DESC,
                p.prediction_id DESC
        ) AS prediction_rank
    FROM public.predictions p
    WHERE p.prediction_date = :prediction_date
)
SELECT
    c.customer_id,
    c.country,
    s.cluster_id,
    s.segment_name,
    p.prediction_id,
    p.prediction_date,
    p.prediction_horizon_days,
    p.churn_probability,
    p.churn_threshold,
    p.churn_class,
    p.predicted_clv,
    p.churn_model_name,
    p.clv_model_name
FROM ranked_predictions p
JOIN public.customers c
    ON p.customer_id = c.customer_id
JOIN public.segments s
    ON p.customer_id = s.customer_id
    AND p.prediction_date = s.prediction_date
WHERE p.prediction_rank = 1
ORDER BY c.customer_id
"""


MONTHLY_REVENUE_QUERY = """
SELECT
    DATE_TRUNC('month', invoice_date)::date AS month,

    COALESCE(
        SUM(transaction_value) FILTER (
            WHERE transaction_type = 'purchase'
        ),
        0
    ) AS gross_revenue,

    COALESCE(
        ABS(
            SUM(transaction_value) FILTER (
                WHERE transaction_type = 'return'
            )
        ),
        0
    ) AS return_value,

    COUNT(DISTINCT invoice) FILTER (
        WHERE transaction_type = 'purchase'
    ) AS orders,

    COALESCE(
        SUM(quantity) FILTER (
            WHERE transaction_type = 'purchase'
        ),
        0
    ) AS purchased_units,

    COUNT(DISTINCT customer_id) FILTER (
        WHERE transaction_type = 'purchase'
    ) AS active_customers

FROM public.transactions
WHERE transaction_type IN ('purchase', 'return')
GROUP BY DATE_TRUNC('month', invoice_date)::date
ORDER BY month
"""


class DashboardDataError(RuntimeError):
    """Represent unavailable or invalid dashboard data."""


def assign_value_tiers(
    customers: pd.DataFrame,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Assign stable value tiers using full-population CLV quantiles."""

    frame = customers.copy()

    if "predicted_clv" not in frame.columns:
        raise DashboardDataError(
            "Predicted CLV column is missing"
        )

    tiers = settings["value_tiers"]

    lower_quantile = float(tiers["lower_quantile"])
    upper_quantile = float(tiers["upper_quantile"])

    if not 0 < lower_quantile < upper_quantile < 1:
        raise DashboardDataError(
            "Invalid value-tier quantiles"
        )

    labels = tiers["labels"]

    if frame.empty:

        frame["value_tier"] = pd.Series(
            dtype="object"
        )

        return frame, {}

    values = pd.to_numeric(
        frame["predicted_clv"],
        errors="raise",
    )

    if not np.isfinite(values.to_numpy()).all():
        raise DashboardDataError(
            "Invalid predicted CLV values"
        )

    lower = float(
        values.quantile(lower_quantile)
    )

    upper = float(
        values.quantile(upper_quantile)
    )

    frame["predicted_clv"] = values

    frame["value_tier"] = np.select(
        [
            values <= lower,
            values >= upper,
        ],
        [
            labels["low"],
            labels["high"],
        ],
        default=labels["medium"],
    )

    thresholds = {
        "lower": lower,
        "upper": upper,
    }

    logger.info(
        "Dashboard value tiers assigned | "
        "customers=%d | lower=%.4f | upper=%.4f",
        len(frame),
        lower,
        upper,
    )

    return frame, thresholds


def validate_customer_data(
    customers: pd.DataFrame,
) -> None:
    """Validate customer prediction records retrieved from PostgreSQL."""

    required = {
        "customer_id",
        "country",
        "cluster_id",
        "segment_name",
        "prediction_id",
        "prediction_date",
        "prediction_horizon_days",
        "churn_probability",
        "churn_threshold",
        "churn_class",
        "predicted_clv",
    }

    missing = required.difference(
        customers.columns
    )

    if missing:
        raise DashboardDataError(
            f"Missing customer columns: {sorted(missing)}"
        )

    if customers.empty:
        return

    if customers[list(required)].isna().any().any():
        raise DashboardDataError(
            "Null values found in customer predictions"
        )

    if customers["customer_id"].duplicated().any():
        raise DashboardDataError(
            "Duplicate customer predictions found"
        )

    if customers["prediction_id"].duplicated().any():
        raise DashboardDataError(
            "Duplicate prediction identifiers found"
        )

    probabilities = customers[
        "churn_probability"
    ].to_numpy(dtype=float)

    thresholds = customers[
        "churn_threshold"
    ].to_numpy(dtype=float)

    clv_values = customers[
        "predicted_clv"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise DashboardDataError(
            "Non-finite churn probabilities"
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise DashboardDataError(
            "Churn probabilities outside valid range"
        )

    if not (
        (thresholds > 0)
        & (thresholds < 1)
    ).all():
        raise DashboardDataError(
            "Invalid churn thresholds"
        )

    if not np.isfinite(clv_values).all():
        raise DashboardDataError(
            "Non-finite predicted CLV values"
        )

    if not customers["churn_class"].isin(
        [0, 1]
    ).all():
        raise DashboardDataError(
            "Invalid churn classification"
        )

    expected_classes = (
        probabilities >= thresholds
    ).astype(int)

    if not np.array_equal(
        expected_classes,
        customers["churn_class"].to_numpy(),
    ):
        raise DashboardDataError(
            "Inconsistent churn classification"
        )


def load_customer_snapshot(
    database: DatabaseManager,
    prediction_date: date,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Retrieve one prediction per segmented customer."""

    started = perf_counter()

    try:

        with database.engine.begin() as connection:

            connection.execute(
                text("SET TRANSACTION READ ONLY")
            )

            customers = pd.read_sql_query(
                text(CUSTOMER_QUERY),
                connection,
                params={
                    "prediction_date": prediction_date,
                },
            )

        validate_customer_data(customers)

        customers, thresholds = assign_value_tiers(
            customers,
            settings,
        )

    except Exception as exc:

        logger.exception(
            "Unable to load dashboard customer snapshot"
        )

        raise DashboardDataError(
            "Unable to retrieve customer analytics"
        ) from exc

    logger.info(
        "Dashboard customer snapshot loaded | "
        "rows=%d | duration_ms=%.3f",
        len(customers),
        (perf_counter() - started) * 1000,
    )

    return customers, thresholds


def load_monthly_revenue(
    database: DatabaseManager,
) -> pd.DataFrame:
    """Retrieve monthly historical sales and revenue aggregates."""

    started = perf_counter()

    try:

        with database.engine.begin() as connection:

            connection.execute(
                text("SET TRANSACTION READ ONLY")
            )

            revenue = pd.read_sql_query(
                text(MONTHLY_REVENUE_QUERY),
                connection,
            )

        revenue["month"] = pd.to_datetime(
            revenue["month"],
            errors="raise",
        )

        for column in (
            "gross_revenue",
            "return_value",
        ):

            revenue[column] = pd.to_numeric(
                revenue[column],
                errors="raise",
            )

            if not np.isfinite(
                revenue[column].to_numpy(dtype=float)
            ).all():
                raise DashboardDataError(
                    f"Invalid monthly revenue column: {column}"
                )

        revenue["net_revenue"] = (
            revenue["gross_revenue"]
            - revenue["return_value"]
        )

        revenue["average_order_value"] = (
            revenue["gross_revenue"]
            .div(
                revenue["orders"].replace(0, np.nan)
            )
            .fillna(0.0)
        )

        if revenue["month"].duplicated().any():
            raise DashboardDataError(
                "Duplicate monthly revenue records"
            )

        revenue = revenue.sort_values(
            "month"
        ).reset_index(drop=True)

    except Exception as exc:

        logger.exception(
            "Unable to load dashboard monthly revenue"
        )

        raise DashboardDataError(
            "Unable to retrieve historical revenue"
        ) from exc

    logger.info(
        "Dashboard monthly revenue loaded | "
        "months=%d | duration_ms=%.3f",
        len(revenue),
        (perf_counter() - started) * 1000,
    )

    return revenue


def summarize_customers(
    customers: pd.DataFrame,
) -> dict[str, int | float]:
    """Calculate dashboard metrics for the supplied customer population."""

    total = len(customers)

    if total == 0:

        return {
            "total_customers": 0,
            "predicted_churn": 0,
            "predicted_non_churn": 0,
            "churn_rate": 0.0,
            "mean_churn_probability": 0.0,
            "mean_predicted_clv": 0.0,
            "total_predicted_clv": 0.0,
        }

    churned = int(
        customers["churn_class"].sum()
    )

    return {
        "total_customers": total,
        "predicted_churn": churned,
        "predicted_non_churn": total - churned,
        "churn_rate": churned / total,
        "mean_churn_probability": float(
            customers["churn_probability"].mean()
        ),
        "mean_predicted_clv": float(
            customers["predicted_clv"].mean()
        ),
        "total_predicted_clv": float(
            customers["predicted_clv"].sum()
        ),
    }


def summarize_segments(
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate business-readable customer segment statistics."""

    summary = (
        customers
        .groupby(
            ["cluster_id", "segment_name"],
            observed=True,
        )
        .agg(
            customers=("customer_id", "count"),
            predicted_churn=("churn_class", "sum"),
            mean_churn_probability=(
                "churn_probability",
                "mean",
            ),
            mean_predicted_clv=(
                "predicted_clv",
                "mean",
            ),
            total_predicted_clv=(
                "predicted_clv",
                "sum",
            ),
        )
        .reset_index()
    )

    summary["predicted_non_churn"] = (
        summary["customers"]
        - summary["predicted_churn"]
    )

    summary["churn_rate"] = (
        summary["predicted_churn"]
        / summary["customers"]
    )

    summary["customer_share"] = (
        summary["customers"] / max(len(customers), 1)
    )

    return summary.sort_values(
        "customers",
        ascending=False,
    ).reset_index(drop=True)

def get_filter_options(
    customers: pd.DataFrame,
    settings: dict[str, Any],
) -> dict[str, list[str]]:
    """Return available filter options from the full customer snapshot."""

    required = {
        "segment_name",
        "country",
        "value_tier",
    }

    missing = required.difference(customers.columns)

    if missing:
        raise DashboardDataError(
            f"Missing filter columns: {sorted(missing)}"
        )

    labels = settings["value_tiers"]["labels"]

    tier_order = [
        labels["low"],
        labels["medium"],
        labels["high"],
    ]

    available_tiers = set(
        customers["value_tier"].dropna().unique()
    )

    return {
        "segments": sorted(
            customers["segment_name"]
            .dropna()
            .unique()
            .tolist()
        ),
        "countries": sorted(
            customers["country"]
            .dropna()
            .unique()
            .tolist()
        ),
        "value_tiers": [
            tier
            for tier in tier_order
            if tier in available_tiers
        ],
    }


def filter_customers(
    customers: pd.DataFrame,
    segments: list[str] | None = None,
    countries: list[str] | None = None,
    value_tiers: list[str] | None = None,
) -> pd.DataFrame:
    """Filter customers without changing their original value tiers."""

    required = {
        "segment_name",
        "country",
        "value_tier",
    }

    missing = required.difference(customers.columns)

    if missing:
        raise DashboardDataError(
            f"Missing filter columns: {sorted(missing)}"
        )

    mask = pd.Series(
        True,
        index=customers.index,
        dtype=bool,
    )

    selections = {
        "segment_name": segments,
        "country": countries,
        "value_tier": value_tiers,
    }

    for column, selected in selections.items():

        if selected is None:
            continue

        mask &= customers[column].isin(selected)

    filtered = customers.loc[mask].copy()

    logger.info(
        "Dashboard customer filters applied | "
        "original_rows=%d | filtered_rows=%d",
        len(customers),
        len(filtered),
    )

    return filtered.reset_index(drop=True)
def build_churn_leaderboard(
    customers: pd.DataFrame,
    settings: dict[str, Any],
    limit: int | None = None,
) -> pd.DataFrame:
    """Rank predicted churn customers by value tier and risk score."""

    required = {
        "customer_id",
        "country",
        "segment_name",
        "value_tier",
        "churn_probability",
        "churn_class",
        "predicted_clv",
    }

    missing = required.difference(customers.columns)

    if missing:
        raise DashboardDataError(
            f"Missing leaderboard columns: {sorted(missing)}"
        )

    if limit is not None and (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
    ):
        raise DashboardDataError(
            "Leaderboard limit must be a positive integer"
        )

    if customers["customer_id"].duplicated().any():
        raise DashboardDataError(
            "Duplicate leaderboard customers"
        )

    labels = settings["value_tiers"]["labels"]

    tier_priority = {
        labels["high"]: 1,
        labels["medium"]: 2,
        labels["low"]: 3,
    }

    if len(tier_priority) != 3:
        raise DashboardDataError(
            "Value-tier labels must be unique"
        )

    if not customers["value_tier"].isin(
        tier_priority
    ).all():
        raise DashboardDataError(
            "Unknown customer value tier"
        )

    if not customers["churn_class"].isin(
        [0, 1]
    ).all():
        raise DashboardDataError(
            "Invalid churn classification"
        )

    probabilities = customers[
        "churn_probability"
    ].to_numpy(dtype=float)

    clv_values = customers[
        "predicted_clv"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise DashboardDataError(
            "Invalid churn probability"
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise DashboardDataError(
            "Churn probability outside valid range"
        )

    if not np.isfinite(clv_values).all():
        raise DashboardDataError(
            "Invalid predicted CLV"
        )

    ranked = customers.loc[
        customers["churn_class"].eq(1)
    ].copy()

    ranked["tier_priority"] = (
        ranked["value_tier"].map(tier_priority)
    )

    ranked["priority_score"] = (
        ranked["predicted_clv"].clip(lower=0)
        * ranked["churn_probability"]
    )

    ranked = ranked.sort_values(
        by=[
            "tier_priority",
            "priority_score",
            "churn_probability",
            "predicted_clv",
            "customer_id",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "rank",
        np.arange(
            1,
            len(ranked) + 1,
            dtype=np.int64,
        ),
    )

    ranked = ranked.drop(
        columns=["tier_priority"]
    )

    total_ranked = len(ranked)

    if limit is not None:

        ranked = ranked.head(limit).copy()

    logger.info(
        "Churn leaderboard prepared | "
        "customers=%d | at_risk=%d | displayed=%d",
        len(customers),
        total_ranked,
        len(ranked),
    )

    return ranked


def summarize_churn_leaderboard(
    customers: pd.DataFrame,
    settings: dict[str, Any],
) -> dict[str, int | float]:
    """Summarize at-risk customers in the selected population."""

    ranked = build_churn_leaderboard(
        customers,
        settings,
    )

    high_label = settings["value_tiers"][
        "labels"
    ]["high"]

    high_value_customers = customers.loc[
        customers["value_tier"].eq(high_label)
    ]

    high_value_at_risk = ranked.loc[
        ranked["value_tier"].eq(high_label)
    ]

    high_value_count = len(high_value_customers)

    at_risk_count = len(high_value_at_risk)

    return {
        "total_customers": len(customers),
        "total_at_risk": len(ranked),
        "high_value_customers": high_value_count,
        "high_value_at_risk": at_risk_count,
        "high_value_churn_rate": (
            at_risk_count / high_value_count
            if high_value_count > 0
            else 0.0
        ),
        "high_value_at_risk_clv": float(
            high_value_at_risk["predicted_clv"].sum()
        ),
        "total_at_risk_clv": float(
            ranked["predicted_clv"].sum()
        ),
    }

def prepare_forecast_history(
    revenue: pd.DataFrame,
) -> pd.DataFrame:
    """Prepare complete historical months for revenue forecasting."""

    required = {
        "month",
        "net_revenue",
    }

    missing = required.difference(revenue.columns)

    if missing:
        raise DashboardDataError(
            f"Missing forecast columns: {sorted(missing)}"
        )

    history = revenue[
        ["month", "net_revenue"]
    ].copy()

    if history.empty:
        return history

    history["month"] = pd.to_datetime(
        history["month"],
        errors="raise",
    )

    history["net_revenue"] = pd.to_numeric(
        history["net_revenue"],
        errors="raise",
    )

    if history["month"].isna().any():
        raise DashboardDataError(
            "Invalid historical revenue dates"
        )

    if history["month"].duplicated().any():
        raise DashboardDataError(
            "Duplicate historical revenue months"
        )

    if not history["month"].dt.is_month_start.all():
        raise DashboardDataError(
            "Revenue dates must represent month starts"
        )

    if not np.isfinite(
        history["net_revenue"].to_numpy(dtype=float)
    ).all():
        raise DashboardDataError(
            "Non-finite historical revenue values"
        )

    history = history.sort_values(
        "month"
    ).reset_index(drop=True)

    expected_months = pd.date_range(
        start=history["month"].iloc[0],
        end=history["month"].iloc[-1],
        freq="MS",
    )

    if not history["month"].tolist() == (
        expected_months.tolist()
    ):
        raise DashboardDataError(
            "Historical revenue contains missing months"
        )

    # Conservatively exclude both dataset boundary months.
    history = history.iloc[1:-1].copy()

    return history.reset_index(drop=True)


def forecast_monthly_revenue(
    revenue: pd.DataFrame,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Generate a recursive moving-average net revenue forecast."""

    forecast_settings = settings["forecast"]

    method = forecast_settings["method"]

    window = forecast_settings["window_months"]

    horizon = forecast_settings["horizon_months"]

    if method != "moving_average":
        raise DashboardDataError(
            "Unsupported revenue forecasting method"
        )

    for name, value in (
        ("Forecast window", window),
        ("Forecast horizon", horizon),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise DashboardDataError(
                f"{name} must be a positive integer"
            )

    history = prepare_forecast_history(revenue)

    if len(history) < window:
        raise DashboardDataError(
            "Insufficient complete months for forecasting"
        )

    values = history[
        "net_revenue"
    ].astype(float).tolist()

    last_month = history["month"].iloc[-1]

    forecast_dates = pd.date_range(
        start=last_month + pd.offsets.MonthBegin(1),
        periods=horizon,
        freq="MS",
    )

    records = []

    for month in forecast_dates:

        predicted_revenue = float(
            np.mean(values[-window:])
        )

        if not np.isfinite(predicted_revenue):
            raise DashboardDataError(
                "Invalid forecast revenue value"
            )

        records.append({
            "month": month,
            "forecast_net_revenue": predicted_revenue,
        })

        values.append(predicted_revenue)

    result = pd.DataFrame.from_records(records)

    logger.info(
        "Revenue forecast generated | "
        "training_months=%d | window=%d | horizon=%d",
        len(history),
        window,
        horizon,
    )

    return result


def summarize_revenue(
    revenue: pd.DataFrame,
) -> dict[str, int | float]:
    """Summarize historical sales and revenue metrics."""

    required = {
        "gross_revenue",
        "return_value",
        "net_revenue",
        "orders",
        "purchased_units",
    }

    missing = required.difference(revenue.columns)

    if missing:
        raise DashboardDataError(
            f"Missing revenue columns: {sorted(missing)}"
        )

    gross = float(
        revenue["gross_revenue"].sum()
    )

    returns = float(
        revenue["return_value"].sum()
    )

    net = float(
        revenue["net_revenue"].sum()
    )

    orders = int(
        revenue["orders"].sum()
    )

    purchased_units = int(
        revenue["purchased_units"].sum()
    )

    return {
        "historical_months": len(revenue),
        "gross_revenue": gross,
        "return_value": returns,
        "net_revenue": net,
        "orders": orders,
        "purchased_units": purchased_units,
        "average_order_value": (
            gross / orders
            if orders > 0
            else 0.0
        ),
        "return_value_rate": (
            returns / gross
            if gross > 0
            else 0.0
        ),
    }