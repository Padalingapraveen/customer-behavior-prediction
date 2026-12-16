"""Streamlit dashboard for the Customer Behavior Prediction Platform."""

import logging
from datetime import date
from time import perf_counter
from typing import Any

import pandas as pd

import streamlit as st
import plotly.graph_objects as go
from api.database import DatabaseManager, create_database_manager
from frontend.data_service import (
    DashboardDataError,
    build_churn_leaderboard,
    filter_customers,
    forecast_monthly_revenue,
    get_filter_options,
    load_customer_snapshot,
    load_monthly_revenue,
    prepare_forecast_history,
    summarize_churn_leaderboard,
    summarize_customers,
    summarize_revenue,
    summarize_segments,
)
from src.utils.config import load_config


logger = logging.getLogger(__name__)


def load_dashboard_settings() -> dict[str, Any]:
    """Load and validate the dashboard configuration."""

    config = load_config()
    settings = config["dashboard"]

    lower = settings["value_tiers"]["lower_quantile"]
    upper = settings["value_tiers"]["upper_quantile"]

    if not 0 < lower < upper < 1:
        raise ValueError(
            "Invalid dashboard value-tier quantiles"
        )

    if settings["cache"]["ttl_seconds"] <= 0:
        raise ValueError(
            "Dashboard cache TTL must be positive"
        )

    if settings["leaderboard"]["default_limit"] <= 0:
        raise ValueError(
            "Leaderboard limit must be positive"
        )

    forecast = settings["forecast"]

    if forecast["method"] != "moving_average":
        raise ValueError(
            "Unsupported dashboard forecasting method"
        )

    if forecast["window_months"] <= 0:
        raise ValueError(
            "Forecast window must be positive"
        )

    if forecast["horizon_months"] <= 0:
        raise ValueError(
            "Forecast horizon must be positive"
        )

    if (
        settings["performance_targets"]
        ["full_segment_load_seconds"] <= 0
    ):
        raise ValueError(
            "Dashboard performance target must be positive"
        )

    return settings


@st.cache_resource(show_spinner=False)
def get_database_manager() -> DatabaseManager:
    """Reuse the existing database connection pool."""

    return create_database_manager()


@st.cache_data(
    ttl=load_config()["dashboard"]["cache"]["ttl_seconds"],
    show_spinner=False,
)
def get_customer_snapshot(
    prediction_date: date,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Retrieve and cache the PostgreSQL customer snapshot."""

    database = get_database_manager()

    return load_customer_snapshot(
        database,
        prediction_date,
        settings,
    )


@st.cache_data(
    ttl=load_config()["dashboard"]["cache"]["ttl_seconds"],
    show_spinner=False,
)
def get_monthly_revenue() -> pd.DataFrame:
    """Retrieve and cache historical monthly revenue."""

    database = get_database_manager()

    return load_monthly_revenue(database)


def format_currency(
    amount: float,
    settings: dict[str, Any],
) -> str:
    """Format a monetary value using dashboard currency settings."""

    symbol = settings["visualization"]["currency_symbol"]

    return f"{symbol}{amount:,.2f}"


def render_header(
    settings: dict[str, Any],
) -> None:
    """Render the dashboard title and organization."""

    st.caption(settings["organization"])

    st.title(settings["title"])

    st.markdown(
        "Customer segmentation, churn risk, "
        "lifetime value and revenue intelligence."
    )

    st.divider()


def render_sidebar(
    config: dict[str, Any],
) -> str:
    """Display dashboard navigation and snapshot information."""

    features = config["features"]

    prediction_date = date.fromisoformat(
        str(features["prediction_date"])
    )

    with st.sidebar:

        st.header("Analytics workspace")

        page = st.radio(
            "Dashboard view",
            [
                "Customer Segmentation",
                "Churn Risk Leaderboard",
                "Sales & Revenue Trends",
                "Individual Customer Explainability",
                "Batch Customer Prediction",
            ],
            index=0,
        )

        st.divider()

        st.caption("Historical prediction snapshot")

        st.write(
            prediction_date.strftime("%d %B %Y")
        )

        st.caption("Prediction horizon")

        st.write(
            f'{features["churn_window_days"]} days'
        )

        st.divider()

        st.caption("Data source")

        st.write("PostgreSQL")

        st.caption(
            "Predictions are retrieved from PostgreSQL "
            "without recomputing the trained models."
        )

    return page

def reset_customer_filters() -> None:
    """Reset customer filters to the complete population."""

    st.session_state["filter_segments"] = []
    st.session_state["filter_countries"] = []
    st.session_state["filter_value_tiers"] = []


def render_customer_filters(
    customers: pd.DataFrame,
    thresholds: dict[str, float],
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Render interactive filters and return matching customers."""

    options = get_filter_options(
        customers,
        settings,
    )

    with st.sidebar:

        st.divider()

        st.subheader("Customer filters")

        selected_segments = st.multiselect(
            "Customer segment",
            options=options["segments"],
            key="filter_segments",
            placeholder="All customer segments",
        )

        selected_countries = st.multiselect(
            "Country",
            options=options["countries"],
            key="filter_countries",
            placeholder="All countries",
        )

        selected_tiers = st.multiselect(
            "Value tier",
            options=options["value_tiers"],
            key="filter_value_tiers",
            placeholder="All value tiers",
        )

        st.button(
            "Reset filters",
            on_click=reset_customer_filters,
            width="stretch",
            key="reset_customer_filters",
        )

        filtered = filter_customers(
            customers,
            segments=selected_segments or None,
            countries=selected_countries or None,
            value_tiers=selected_tiers or None,
        )

        total = len(customers)

        matched = len(filtered)

        percentage = (
            matched / total * 100
            if total > 0
            else 0.0
        )

        st.caption(
            f"Showing {matched:,} of "
            f"{total:,} customers "
            f"({percentage:.2f}%)"
        )

        st.progress(
            matched / total
            if total > 0
            else 0.0
        )

        if thresholds:

            with st.expander("Value-tier definitions"):

                lower = format_currency(
                    thresholds["lower"],
                    settings,
                )

                upper = format_currency(
                    thresholds["upper"],
                    settings,
                )

                labels = settings["value_tiers"][
                    "labels"
                ]

                st.write(
                    f'{labels["low"]}: '
                    f"At or below {lower}"
                )

                st.write(
                    f'{labels["medium"]}: '
                    f"Between {lower} and {upper}"
                )

                st.write(
                    f'{labels["high"]}: '
                    f"At or above {upper}, "
                    "excluding Low Value customers"
                )

                st.caption(
                    "Displayed thresholds are rounded. "
                    "Classification uses full precision "
                    "from the complete customer snapshot."
                )

    logger.info(
        "Dashboard filters rendered | "
        "segments=%d | countries=%d | tiers=%d | "
        "matched=%d",
        len(selected_segments),
        len(selected_countries),
        len(selected_tiers),
        len(filtered),
    )

    return filtered

def render_database_status(
    database: DatabaseManager,
) -> bool:
    """Verify database availability."""

    if not database.check_health():

        logger.warning(
            "Dashboard database connectivity check failed"
        )

        st.error(
            "The historical database is currently unavailable. "
            "Ensure PostgreSQL is running and try again."
        )

        return False

    logger.info(
        "Dashboard database connectivity check passed"
    )

    return True


def render_customer_metrics(
    customers: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Render customer-level business intelligence metrics."""

    summary = summarize_customers(customers)

    first, second, third, fourth = st.columns(4)

    first.metric(
        "Scored customers",
        f'{summary["total_customers"]:,}',
    )

    second.metric(
        "Predicted churn rate",
        f'{summary["churn_rate"]:.2%}',
    )

    third.metric(
        "Predicted churn customers",
        f'{summary["predicted_churn"]:,}',
    )

    fourth.metric(
        "Average predicted CLV",
        format_currency(
            float(summary["mean_predicted_clv"]),
            settings,
        ),
    )

    st.caption(
        "Churn classifications and CLV are model predictions "
        "for the configured historical snapshot and horizon."
    )

def render_segment_distribution(
    segments: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Render customer population distribution by segment."""

    visualization = settings["visualization"]

    display = segments.sort_values(
        "customers",
        ascending=True,
    )

    names = display["segment_name"].tolist()

    values = display["customers"].tolist()

    colors = [
        visualization["segment_colors"].get(
            name,
            "#64748B",
        )
        for name in names
    ]

    figure = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=names,
                orientation="h",
                marker_color=colors,
                text=values,
                texttemplate="%{text:,}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "%{y}<br>"
                    "Customers: %{x:,}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    figure.update_layout(
        title="Customer distribution by segment",
        template=visualization["template"],
        xaxis_title="Customers",
        yaxis_title="Customer segment",
        showlegend=False,
        yaxis={
            "categoryorder": "array",
            "categoryarray": names,
        },
        margin={
            "l": 10,
            "r": 30,
            "t": 50,
            "b": 10,
        },
        height=380,
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="segment_distribution",
    )

def render_segment_churn(
    segments: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Render the predicted churn rate for each segment."""

    visualization = settings["visualization"]

    display = segments.sort_values(
        "churn_rate",
        ascending=True,
    )

    names = display["segment_name"].tolist()

    rates = display["churn_rate"].tolist()

    colors = [
        visualization["segment_colors"].get(
            name,
            "#64748B",
        )
        for name in names
    ]

    figure = go.Figure(
        data=[
            go.Bar(
                x=rates,
                y=names,
                orientation="h",
                marker_color=colors,
                text=rates,
                texttemplate="%{text:.1%}",
                textposition="outside",
                cliponaxis=False,
                customdata=display[
                    [
                        "customers",
                        "predicted_churn",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "%{y}<br>"
                    "Predicted churn rate: %{x:.2%}<br>"
                    "Customers: %{customdata[0]:,}<br>"
                    "Predicted churn: %{customdata[1]:,}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    figure.update_xaxes(
        tickformat=".0%",
        range=[0, 1.12],
    )

    figure.update_layout(
        title="Predicted churn by segment",
        template=visualization["template"],
        xaxis_title="Predicted churn rate",
        yaxis_title="Customer segment",
        showlegend=False,
        yaxis={
            "categoryorder": "array",
            "categoryarray": names,
        },
        margin={
            "l": 10,
            "r": 30,
            "t": 50,
            "b": 10,
        },
        height=380,
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="segment_churn",
    )



def render_segment_table(
    segments: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Display detailed customer segment statistics."""

    symbol = settings["visualization"][
        "currency_symbol"
    ]

    display = segments[
        [
            "segment_name",
            "customers",
            "customer_share",
            "predicted_churn",
            "churn_rate",
            "mean_predicted_clv",
            "total_predicted_clv",
        ]
    ].copy()

    display["customer_share"] *= 100
    display["churn_rate"] *= 100

    st.subheader("Customer segment summary")

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "segment_name": st.column_config.TextColumn(
                "Customer segment"
            ),
            "customers": st.column_config.NumberColumn(
                "Customers",
                format="%d",
            ),
            "customer_share": st.column_config.NumberColumn(
                "Population share",
                format="%.2f%%",
            ),
            "predicted_churn": st.column_config.NumberColumn(
                "Predicted churn",
                format="%d",
            ),
            "churn_rate": st.column_config.NumberColumn(
                "Churn rate",
                format="%.2f%%",
            ),
            "mean_predicted_clv": st.column_config.NumberColumn(
                "Average predicted CLV",
                format=f"{symbol}%.2f",
            ),
            "total_predicted_clv": st.column_config.NumberColumn(
                "Total predicted CLV",
                format=f"{symbol}%.2f",
            ),
        },
    )


def render_segmentation(
    customers: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Render the filtered customer segmentation view."""

    st.header("Customer segmentation")

    if customers.empty:

        st.warning(
            "No customers match the selected filters. "
            "Change or reset the filters to continue."
        )

        return

    render_customer_metrics(
        customers,
        settings,
    )

    segments = summarize_segments(customers)

    left, right = st.columns(2)

    with left:

        render_segment_distribution(
            segments,
            settings,
        )

    with right:

        render_segment_churn(
            segments,
            settings,
        )

    render_segment_table(
        segments,
        settings,
    )

def render_leaderboard_metrics(
    summary: dict[str, int | float],
    settings: dict[str, Any],
) -> None:
    """Render churn-risk prioritization metrics."""

    first, second, third, fourth = st.columns(4)

    first.metric(
        "Customers at risk",
        f'{summary["total_at_risk"]:,}',
    )

    second.metric(
        "High Value at risk",
        f'{summary["high_value_at_risk"]:,}',
    )

    third.metric(
        "High Value churn rate",
        f'{summary["high_value_churn_rate"]:.2%}',
    )

    fourth.metric(
        "High Value at-risk CLV",
        format_currency(
            float(summary["high_value_at_risk_clv"]),
            settings,
        ),
    )

    st.caption(
        f'High Value population: '
        f'{summary["high_value_customers"]:,} | '
        f'Selected customers: '
        f'{summary["total_customers"]:,}'
    )

    st.caption(
        "At-risk CLV represents predicted customer value, "
        "not confirmed financial loss."
    )

def render_leaderboard_chart(
    ranked: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Visualize the highest-priority customer opportunities."""
    import plotly.express as px

    visualization = settings["visualization"]

    display = ranked.copy()

    display["customer_label"] = (
        display["customer_id"].astype(str)
    )

    figure = px.bar(
        display,
        x="priority_score",
        y="customer_label",
        orientation="h",
        color="segment_name",
        color_discrete_map=visualization[
            "segment_colors"
        ],
        template=visualization["template"],
        hover_data={
            "rank": True,
            "country": True,
            "value_tier": True,
            "churn_probability": ":.2%",
            "predicted_clv": ":,.2f",
            "priority_score": ":,.2f",
        },
        labels={
            "customer_label": "Customer ID",
            "priority_score": "Priority score",
            "segment_name": "Customer segment",
            "value_tier": "Value tier",
            "churn_probability": "Churn probability",
            "predicted_clv": "Predicted CLV",
        },
        title="Customer retention priorities",
    )

    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=(
            display["customer_label"]
            .tolist()[::-1]
        ),
    )

    figure.update_layout(
        height=max(
            380,
            min(950, len(display) * 28 + 120),
        ),
        legend={
            "orientation": "h",
            "y": -0.12,
        },
        margin={
            "l": 10,
            "r": 20,
            "t": 55,
            "b": 80,
        },
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="churn_priority_chart",
    )



def render_leaderboard_table(
    ranked: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Display prioritized customers with risk and value details."""

    symbol = settings["visualization"][
        "currency_symbol"
    ]

    columns = [
        "rank",
        "customer_id",
        "country",
        "segment_name",
        "value_tier",
        "churn_probability",
        "predicted_clv",
        "priority_score",
    ]

    display = ranked[columns].copy()

    display["churn_probability"] *= 100

    st.subheader("Priority customer leaderboard")

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn(
                "Rank",
                format="%d",
            ),
            "customer_id": st.column_config.NumberColumn(
                "Customer ID",
                format="%d",
            ),
            "country": st.column_config.TextColumn(
                "Country"
            ),
            "segment_name": st.column_config.TextColumn(
                "Customer segment"
            ),
            "value_tier": st.column_config.TextColumn(
                "Value tier"
            ),
            "churn_probability": (
                st.column_config.ProgressColumn(
                    "Churn risk",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.2f%%",
                )
            ),
            "predicted_clv": (
                st.column_config.NumberColumn(
                    "Predicted CLV",
                    format=f"{symbol}%.2f",
                )
            ),
            "priority_score": (
                st.column_config.NumberColumn(
                    "Priority score",
                    format="%.2f",
                )
            ),
        },
    )

def render_leaderboard_workspace(
    customers: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Render the high-value churn-risk customer leaderboard."""

    st.header("High-value churn-risk leaderboard")

    st.caption(
        "Identify high-value customers requiring "
        "prioritized retention attention."
    )

    if customers.empty:

        st.warning(
            "No customers match the selected filters. "
            "Change or reset the filters to continue."
        )

        return

    summary = summarize_churn_leaderboard(
        customers,
        settings,
    )

    render_leaderboard_metrics(
        summary,
        settings,
    )

    if summary["total_at_risk"] == 0:

        st.info(
            "No predicted churn customers are available "
            "within the selected population."
        )

        return

    ranked = build_churn_leaderboard(
        customers,
        settings,
    )

    total_at_risk = len(ranked)

    default_limit = min(
        settings["leaderboard"]["default_limit"],
        total_at_risk,
    )

    maximum_limit = min(
        total_at_risk,
        100,
    )

    selected_limit = st.number_input(
        "Number of customers to display",
        min_value=1,
        max_value=maximum_limit,
        value=min(default_limit, maximum_limit),
        step=1,
        key="leaderboard_limit",
    )

    displayed = ranked.head(
        int(selected_limit)
    ).copy()

    st.caption(
        f"Showing {len(displayed):,} of "
        f"{total_at_risk:,} at-risk customers."
    )

    with st.expander("How customers are ranked"):

        st.markdown(
            """
            1. Include customers classified as churn risks.
            2. Prioritize High Value customers.
            3. Rank within each tier using predicted CLV
               multiplied by churn probability.
            4. Resolve ties using churn probability,
               predicted CLV and Customer ID.
            """
        )

        st.latex(
            r"\text{Priority Score} = "
            r"\max(\text{Predicted CLV}, 0)"
            r"\times \text{Churn Probability}"
        )

        st.caption(
            "The score is a business prioritization "
            "heuristic, not a trained prediction model "
            "or a calibrated estimate of revenue loss."
        )

    render_leaderboard_table(
        displayed,
        settings,
    )

    render_leaderboard_chart(
        displayed,
        settings,
    )

    logger.info(
        "Churn leaderboard rendered | "
        "population=%d | at_risk=%d | displayed=%d",
        len(customers),
        total_at_risk,
        len(displayed),
    )

def render_revenue_trend(
    revenue: pd.DataFrame,
    forecast: pd.DataFrame,
    history: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Plot historical revenue and the moving-average forecast."""

    visualization = settings["visualization"]
    symbol = visualization["currency_symbol"]

    complete = revenue.loc[
        revenue["month"].isin(history["month"])
    ]

    boundary = revenue.loc[
        ~revenue["month"].isin(history["month"])
    ]

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=complete["month"],
            y=complete["net_revenue"],
            mode="lines+markers",
            name="Complete-month net revenue",
            line={"color": "#2563EB", "width": 3},
            hovertemplate=(
                "%{x|%B %Y}<br>"
                f"{symbol}%{{y:,.2f}}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=boundary["month"],
            y=boundary["net_revenue"],
            mode="markers",
            name="Boundary-month actual revenue",
            marker={
                "color": "#64748B",
                "size": 10,
                "symbol": "diamond",
            },
            hovertemplate=(
                "%{x|%B %Y}<br>"
                f"{symbol}%{{y:,.2f}}"
                "<br>Excluded from forecast history"
                "<extra></extra>"
            ),
        )
    )

    forecast_dates = [
        history["month"].iloc[-1],
        *forecast["month"].tolist(),
    ]

    forecast_values = [
        history["net_revenue"].iloc[-1],
        *forecast["forecast_net_revenue"].tolist(),
    ]

    figure.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=forecast_values,
            mode="lines+markers",
            name="Moving-average forecast",
            line={
                "color": "#D97706",
                "width": 3,
                "dash": "dash",
            },
            hovertemplate=(
                "%{x|%B %Y}<br>"
                f"{symbol}%{{y:,.2f}}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        title="Historical net revenue and forecast",
        template=visualization["template"],
        xaxis_title="Month",
        yaxis_title="Net revenue",
        hovermode="x unified",
        height=450,
        legend={
            "orientation": "h",
            "y": -0.2,
        },
        margin={
            "l": 20,
            "r": 20,
            "t": 60,
            "b": 90,
        },
    )

    figure.update_yaxes(
        tickprefix=symbol,
        tickformat=",.0f",
    )

    figure.update_xaxes(
        tickformat="%b %Y",
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="revenue_forecast_chart",
    )


def render_revenue_components(
    revenue: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Compare monthly gross revenue and returned monetary value."""

    visualization = settings["visualization"]
    symbol = visualization["currency_symbol"]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=revenue["month"],
            y=revenue["gross_revenue"],
            name="Gross revenue",
            marker_color="#2563EB",
        )
    )

    figure.add_trace(
        go.Bar(
            x=revenue["month"],
            y=revenue["return_value"],
            name="Return value",
            marker_color="#DC2626",
        )
    )

    figure.update_layout(
        title="Monthly gross revenue and returns",
        template=visualization["template"],
        barmode="group",
        xaxis_title="Month",
        yaxis_title="Revenue",
        height=380,
        legend={"orientation": "h"},
    )

    figure.update_yaxes(
        tickprefix=symbol,
        tickformat=",.0f",
    )

    figure.update_xaxes(
        tickformat="%b %Y",
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="revenue_components_chart",
    )


def render_sales_trend(
    revenue: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Visualize historical monthly purchase order volumes."""
    import plotly.express as px
    visualization = settings["visualization"]

    figure = px.line(
        revenue,
        x="month",
        y="orders",
        markers=True,
        template=visualization["template"],
        title="Monthly purchase orders",
        labels={
            "month": "Month",
            "orders": "Purchase orders",
        },
    )

    figure.update_traces(
        line={"color": "#0F766E", "width": 3},
        hovertemplate=(
            "%{x|%B %Y}<br>"
            "Orders: %{y:,}"
            "<extra></extra>"
        ),
    )

    figure.update_layout(
        height=380,
        showlegend=False,
    )

    figure.update_xaxes(
        tickformat="%b %Y",
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="monthly_sales_chart",
    )


def render_forecast_table(
    forecast: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Display the generated monthly revenue forecast."""

    symbol = settings["visualization"]["currency_symbol"]

    st.subheader("Monthly revenue forecast")

    display = forecast.copy()

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "month": st.column_config.DateColumn(
                "Forecast month",
                format="MMMM YYYY",
            ),
            "forecast_net_revenue": (
                st.column_config.NumberColumn(
                    "Forecast net revenue",
                    format=f"{symbol}%.2f",
                )
            ),
        },
    )

def render_revenue_workspace(
    revenue: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Render historical sales, revenue trends and forecasting."""

    st.header("Sales and revenue intelligence")

    st.caption(
        "Historical sales performance and "
        "monthly net revenue forecasting."
    )

    if revenue.empty:

        st.warning(
            "No historical revenue records are available."
        )

        return

    summary = summarize_revenue(revenue)

    first, second, third, fourth = st.columns(4)

    first.metric(
        "Gross revenue",
        format_currency(
            float(summary["gross_revenue"]),
            settings,
        ),
    )

    second.metric(
        "Return value",
        format_currency(
            float(summary["return_value"]),
            settings,
        ),
    )

    third.metric(
        "Net revenue",
        format_currency(
            float(summary["net_revenue"]),
            settings,
        ),
    )

    fourth.metric(
        "Purchase orders",
        f'{summary["orders"]:,}',
    )

    st.caption(
        f'Historical months: '
        f'{summary["historical_months"]} | '
        f'Purchased units: '
        f'{summary["purchased_units"]:,} | '
        f'Average order value: '
        f'{format_currency(float(summary["average_order_value"]), settings)}'
    )

    st.caption(
        f'Return value rate: '
        f'{summary["return_value_rate"]:.2%}'
    )

    st.caption(
        "Historical revenue includes all eligible purchases "
        "and returns, including anonymous transactions."
    )

    history = prepare_forecast_history(revenue)

    forecast_settings = settings["forecast"]

    try:

        forecast = forecast_monthly_revenue(
            revenue,
            settings,
        )

    except DashboardDataError:

        logger.warning(
            "Revenue forecast unavailable",
            exc_info=True,
        )

        st.warning(
            "A revenue forecast could not be generated "
            "from the available historical observations."
        )

    else:

        render_revenue_trend(
            revenue,
            forecast,
            history,
            settings,
        )

        render_forecast_table(
            forecast,
            settings,
        )

        st.caption(
            f'{forecast_settings["window_months"]}-month '
            f'recursive moving average | '
            f'{forecast_settings["horizon_months"]}-month '
            f'forecast horizon | '
            f'{len(history)} complete training months.'
        )

        with st.expander("Forecast methodology"):

            st.markdown(
                """
                The forecast uses the mean of the most
                recent configured number of complete months.

                Each subsequent forecast incorporates
                previously forecast values.

                Both historical dataset boundary months
                are conservatively excluded.

                Partial-month actual revenue is not
                directly comparable with a complete-month
                revenue forecast.
                """
            )

            st.latex(
                r"\hat{y}_{t+1}="
                r"\frac{1}{w}"
                r"\sum_{i=0}^{w-1}y_{t-i}"
            )

            st.caption(
                "This historical forecasting baseline "
                "does not explicitly model seasonality "
                "or provide prediction intervals."
            )

    st.divider()

    left, right = st.columns(2)

    with left:

        render_revenue_components(
            revenue,
            settings,
        )

    with right:

        render_sales_trend(
            revenue,
            settings,
        )

    st.subheader("Monthly historical revenue")

    st.dataframe(
        revenue,
        hide_index=True,
        width="stretch",
    )

    logger.info(
        "Revenue workspace rendered | "
        "historical_months=%d",
        len(revenue),
    )



def main() -> None:
    """Run the Streamlit customer analytics dashboard."""

    started = perf_counter()

    config = load_config()

    settings = load_dashboard_settings()

    st.set_page_config(
        page_title=settings["title"],
        page_icon="\U0001F4CA",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    render_header(settings)

    page = render_sidebar(config)

    prediction_date = date.fromisoformat(
        str(config["features"]["prediction_date"])
    )

    try:

        database = get_database_manager()

        if not render_database_status(database):
            st.stop()

        if page == "Batch Customer Prediction":
            from frontend.batch_workspace import render_batch_workspace

            render_batch_workspace(config["api"], settings)

        elif page == "Sales & Revenue Trends":

            with st.spinner(
                "Loading historical revenue..."
            ):

                revenue = get_monthly_revenue()

            render_revenue_workspace(
                revenue,
                settings,
            )

        else:

            with st.spinner(
                "Loading customer analytics..."
            ):

                customers, thresholds = (
                    get_customer_snapshot(
                        prediction_date,
                        settings,
                    )
                )

            if page == "Individual Customer Explainability":
                from frontend.customer_workspace import render_customer_workspace

                render_customer_workspace(database, customers, settings)
            else:
                filtered_customers = render_customer_filters(
                    customers,
                    thresholds,
                    settings,
                )

            if page == "Customer Segmentation":

                render_segmentation(
                    filtered_customers,
                    settings,
                )

            elif page == "Churn Risk Leaderboard":

                render_leaderboard_workspace(
                    filtered_customers,
                    settings,
                )

    except DashboardDataError:

        logger.exception(
            "Dashboard data retrieval failed"
        )

        st.error(
            "Unable to retrieve dashboard analytics. "
            "Check PostgreSQL connectivity "
            "and data availability."
        )

        st.stop()

    except Exception:

        logger.exception(
            "Dashboard execution failed"
        )

        st.error(
            "The dashboard encountered "
            "an unexpected error."
        )

        st.stop()

    elapsed = perf_counter() - started

    logger.info(
        "Dashboard view prepared | "
        "page=%s | duration_ms=%.3f",
        page,
        elapsed * 1000,
    )


if __name__ == "__main__":
    main()
