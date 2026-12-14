"""Streamlit dashboard interaction tests using deterministic synthetic data."""

import json
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend import dashboard
from frontend.data_service import DashboardDataError, assign_value_tiers


@pytest.fixture
def dashboard_app(monkeypatch):
    """Exercise the real dashboard entrypoint without connecting to PostgreSQL."""
    settings = dashboard.load_dashboard_settings()
    labels = settings["value_tiers"]["labels"]
    customers = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "country": ["UK", "UK", "France", "UK", "France"],
        "cluster_id": [0, 0, 1, 1, 1],
        "segment_name": ["A", "A", "B", "B", "B"],
        "churn_probability": [.1, .8, .6, .7, .9],
        "churn_class": [0, 1, 1, 1, 1],
        "predicted_clv": [10., 20., 30., 40., 50.],
    })
    customers, thresholds = assign_value_tiers(customers, settings)
    assert customers.value_tier.tolist() == [
        labels["low"], labels["low"], labels["medium"], labels["high"], labels["high"]
    ]
    revenue = pd.DataFrame({
        "month": pd.date_range("2011-01-01", periods=5, freq="MS"),
        "gross_revenue": [910., 110., 210., 310., 1010.],
        "return_value": [10.] * 5,
        "net_revenue": [900., 100., 200., 300., 1000.],
        "orders": [2, 1, 2, 3, 2],
        "purchased_units": [4, 2, 4, 6, 4],
        "active_customers": [1] * 5,
    })
    revenue["average_order_value"] = revenue.gross_revenue / revenue.orders
    db = MagicMock()
    db.check_health.return_value = True
    customer_loader = MagicMock(side_effect=lambda *_: (customers.copy(), thresholds.copy()))
    revenue_loader = MagicMock(side_effect=lambda: revenue.copy())
    monkeypatch.setattr(dashboard, "get_database_manager", lambda: db)
    monkeypatch.setattr(dashboard, "get_customer_snapshot", customer_loader)
    monkeypatch.setattr(dashboard, "get_monthly_revenue", revenue_loader)
    app = AppTest.from_string(
        "from frontend.dashboard import main\nmain()", default_timeout=60
    )
    return app, db, customer_loader, revenue_loader, settings, revenue


def assert_clean(app):
    """Reject unexpected Streamlit exceptions and error elements."""
    assert not app.exception, [item.message for item in app.exception]
    assert not app.error, [item.value for item in app.error]


def metrics(app):
    """Return the rendered KPI labels and values."""
    return {item.label: item.value for item in app.metric}


def widget(items, key):
    """Locate an interactive element by its stable key."""
    return next(item for item in items if item.key == key)


def chart_values(chart):
    """Decode list-backed Graph Objects bar chart values."""
    spec = json.loads(chart.proto.spec)
    return {name: float(value) for trace in spec["data"]
            for name, value in zip(trace["y"], trace["x"])}


def test_segmentation_view_and_chart_values(dashboard_app):
    app, _, customer_loader, revenue_loader, settings, _ = dashboard_app
    app.run()
    assert_clean(app)
    symbol = settings["visualization"]["currency_symbol"]
    assert metrics(app) == {
        "Scored customers": "5", "Predicted churn rate": "80.00%",
        "Predicted churn customers": "4", "Average predicted CLV": f"{symbol}30.00",
    }
    charts = app.get("plotly_chart")
    assert len(charts) == 2
    assert chart_values(charts[0]) == {"A": 2., "B": 3.}
    assert chart_values(charts[1]) == {"A": .5, "B": 1.}
    assert len(app.dataframe[0].value) == 2
    assert len(app.multiselect) == 3
    customer_loader.assert_called_once()
    revenue_loader.assert_not_called()


def test_combined_filters_and_reset(dashboard_app):
    app, _, _, _, settings, _ = dashboard_app
    app.run()
    widget(app.multiselect, "filter_segments").set_value(["B"])
    widget(app.multiselect, "filter_countries").set_value(["UK"])
    widget(app.multiselect, "filter_value_tiers").set_value([settings["value_tiers"]["labels"]["high"]])
    app.run()
    assert_clean(app)
    assert metrics(app)["Scored customers"] == "1"
    assert chart_values(app.get("plotly_chart")[0]) == {"B": 1.}
    app.radio[0].set_value("Churn Risk Leaderboard").run()
    assert_clean(app)
    assert app.dataframe[0].value.customer_id.tolist() == [4]
    app.radio[0].set_value("Customer Segmentation").run()
    assert_clean(app)
    assert metrics(app)["Scored customers"] == "1"
    widget(app.button, "reset_customer_filters").click().run()
    assert_clean(app)
    assert metrics(app)["Scored customers"] == "5"


def test_empty_filter(dashboard_app):
    app, _, _, _, _, _ = dashboard_app
    app.run()
    widget(app.multiselect, "filter_segments").set_value(["A"])
    widget(app.multiselect, "filter_countries").set_value(["France"])
    app.run()
    assert_clean(app)
    assert any("No customers match" in item.value for item in app.warning)
    assert not app.dataframe and not app.get("plotly_chart")
    app.radio[0].set_value("Churn Risk Leaderboard").run()
    assert_clean(app)
    assert any("No customers match" in item.value for item in app.warning)


def test_leaderboard_ranking_and_limit(dashboard_app):
    app, _, _, _, settings, _ = dashboard_app
    app.run()
    app.radio[0].set_value("Churn Risk Leaderboard").run()
    assert_clean(app)
    symbol = settings["visualization"]["currency_symbol"]
    assert metrics(app) == {
        "Customers at risk": "4", "High Value at risk": "2",
        "High Value churn rate": "100.00%", "High Value at-risk CLV": f"{symbol}90.00",
    }
    assert app.dataframe[0].value.customer_id.tolist() == [5, 4, 3, 2]
    assert len(app.get("plotly_chart")) == 1
    widget(app.number_input, "leaderboard_limit").set_value(2).run()
    assert_clean(app)
    assert app.dataframe[0].value.customer_id.tolist() == [5, 4]
    assert app.dataframe[0].value.churn_probability.tolist() == pytest.approx([90., 70.])


def test_non_churn_population(dashboard_app):
    app, _, customer_loader, _, _, _ = dashboard_app
    customers, thresholds = customer_loader()
    customer_loader.side_effect = None
    customer_loader.return_value = (customers.iloc[:1].copy(), thresholds)
    app.run()
    app.radio[0].set_value("Churn Risk Leaderboard").run()
    assert_clean(app)
    assert metrics(app)["Customers at risk"] == "0"
    assert any("No predicted churn customers" in item.value for item in app.info)
    assert not app.dataframe and not app.get("plotly_chart")


def test_revenue_workspace(dashboard_app):
    app, _, customer_loader, revenue_loader, settings, revenue = dashboard_app
    app.run()
    customer_calls = customer_loader.call_count
    app.radio[0].set_value("Sales & Revenue Trends").run()
    assert_clean(app)
    symbol = settings["visualization"]["currency_symbol"]
    assert metrics(app) == {
        "Gross revenue": f"{symbol}2,550.00", "Return value": f"{symbol}50.00",
        "Net revenue": f"{symbol}2,500.00", "Purchase orders": "10",
    }
    assert len(app.get("plotly_chart")) == 3
    assert len(app.dataframe) == 2
    forecast = app.dataframe[0].value
    assert pd.to_datetime(forecast.month).tolist() == pd.date_range(
        "2011-05-01", periods=3, freq="MS"
    ).tolist()
    assert forecast.forecast_net_revenue.tolist() == pytest.approx([200., 700/3, 2200/9])
    pd.testing.assert_frame_equal(app.dataframe[1].value, revenue, check_dtype=False)
    assert not app.multiselect
    assert customer_loader.call_count == customer_calls
    revenue_loader.assert_called_once()


def test_empty_revenue(dashboard_app):
    app, _, _, revenue_loader, _, revenue = dashboard_app
    revenue_loader.side_effect = None
    revenue_loader.return_value = revenue.iloc[:0]
    app.run()
    app.radio[0].set_value("Sales & Revenue Trends").run()
    assert_clean(app)
    assert any("No historical revenue records" in item.value for item in app.warning)
    assert not app.dataframe


def test_insufficient_forecast_history(dashboard_app):
    app, _, _, revenue_loader, _, revenue = dashboard_app
    revenue_loader.side_effect = None
    revenue_loader.return_value = revenue.iloc[:3].copy()
    app.run()
    app.radio[0].set_value("Sales & Revenue Trends").run()
    assert_clean(app)
    assert any("forecast could not be generated" in item.value for item in app.warning)
    assert len(app.get("plotly_chart")) == 2
    assert len(app.dataframe) == 1


def test_database_unavailable(dashboard_app):
    app, db, customer_loader, revenue_loader, _, _ = dashboard_app
    db.check_health.return_value = False
    app.run()
    assert not app.exception
    assert any("database is currently unavailable" in item.value for item in app.error)
    customer_loader.assert_not_called()
    revenue_loader.assert_not_called()


@pytest.mark.parametrize("error,message", [
    (DashboardDataError("test"), "Unable to retrieve dashboard analytics"),
    (RuntimeError("test"), "unexpected error"),
])
def test_customer_loading_failure(dashboard_app, error, message):
    app, _, customer_loader, _, _, _ = dashboard_app
    customer_loader.side_effect = error
    app.run()
    assert not app.exception
    assert any(message in item.value for item in app.error)
