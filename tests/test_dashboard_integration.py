"""Opt-in read-only verification against the populated local PostgreSQL database."""

import os
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import text
from streamlit.testing.v1 import AppTest

from api.database import create_database_manager
from frontend.data_service import (
    build_churn_leaderboard,
    forecast_monthly_revenue,
    load_customer_snapshot,
    load_monthly_revenue,
    summarize_customers,
    summarize_revenue,
)
from src.utils.config import load_config


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_POSTGRES_INTEGRATION") != "1",
    reason="Set RUN_POSTGRES_INTEGRATION=1 for local PostgreSQL integration tests",
)

EXPECTED_COUNTS = {
    "customers": 5942, "transactions": 1033036,
    "segments": 5224, "predictions": 5224,
}


def table_counts(database):
    """Retrieve counts from the four known tables in a read-only transaction."""
    with database.engine.begin() as connection:
        connection.execute(text("SET TRANSACTION READ ONLY"))
        return {
            table: connection.execute(text(f"SELECT COUNT(*) FROM public.{table}")).scalar_one()
            for table in EXPECTED_COUNTS
        }


@pytest.fixture
def local_dashboard_database():
    """Use only the populated local database; never seed or mutate it."""
    database = create_database_manager()
    try:
        url = database.engine.url
        assert url.get_backend_name() == "postgresql"
        assert url.host in {"127.0.0.1", "localhost", "::1"}
        assert url.database == "customer_behavior"
        assert database.check_health()
        before = table_counts(database)
        assert before == EXPECTED_COUNTS
        yield database
        assert table_counts(database) == before
        assert database.engine.pool.checkedout() == 0
    finally:
        database.dispose()


def test_live_dashboard_services(local_dashboard_database):
    database = local_dashboard_database
    config = load_config()
    settings = config["dashboard"]
    cutoff = date.fromisoformat(str(config["features"]["prediction_date"]))
    customers, thresholds = load_customer_snapshot(database, cutoff, settings)
    assert len(customers) == customers.customer_id.nunique() == 5224
    assert thresholds == pytest.approx({"lower": 89.34585257736109, "upper": 391.7133607562678})
    assert summarize_customers(customers)["predicted_churn"] == 3344
    ranked = build_churn_leaderboard(customers, settings)
    assert len(ranked) == 3344
    assert ranked.customer_id.iloc[0] == 14096
    revenue = load_monthly_revenue(database)
    summary = summarize_revenue(revenue)
    assert len(revenue) == 25
    assert summary["gross_revenue"] == pytest.approx(19643861.637, rel=0, abs=0.0001)
    assert summary["return_value"] == pytest.approx(716462.570, rel=0, abs=0.0001)
    assert summary["net_revenue"] == pytest.approx(18927399.067, rel=0, abs=0.0001)
    assert summary["orders"] == 39516
    forecast = forecast_monthly_revenue(revenue, settings)
    december = (1011339.741 + 1061701.220 + 1427124.540) / 3
    january = (1061701.220 + 1427124.540 + december) / 3
    february = (1427124.540 + december + january) / 3
    assert forecast.forecast_net_revenue.tolist() == pytest.approx(
        [december, january, february], rel=0, abs=0.0001
    )


def test_live_dashboard_navigation(local_dashboard_database):
    """Run the real frontend file, including its database cache and views."""
    from unittest.mock import patch

    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    try:
        # Reuse the already validated local manager, avoiding a second pool.
        with patch("api.database.create_database_manager", return_value=local_dashboard_database):
            app = AppTest.from_file(
                str(
    Path(__file__).resolve().parents[1]
    / "frontend"
    / "dashboard.py"
), default_timeout=60
            ).run()
            assert not app.exception and not app.error
            assert {m.label: m.value for m in app.metric}["Scored customers"] == "5,224"
            assert len(app.get("plotly_chart")) == 2
            app.radio[0].set_value("Churn Risk Leaderboard").run()
            assert not app.exception and not app.error
            assert len(app.dataframe[0].value) == 20
            assert app.dataframe[0].value.customer_id.iloc[0] == 14096
            app.radio[0].set_value("Sales & Revenue Trends").run()
            assert not app.exception and not app.error
            assert len(app.get("plotly_chart")) == 3
            assert len(app.dataframe) == 2
            assert len(app.dataframe[0].value) == 3
            assert len(app.dataframe[1].value) == 25
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()
