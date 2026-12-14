"""Permanent unit tests for dashboard analytics and read-only data access."""

from datetime import date
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from frontend import data_service as ds


@pytest.fixture
def dashboard_settings():
    """Return independent dashboard settings for each test."""
    return {
        "value_tiers": {
            "lower_quantile": 0.25,
            "upper_quantile": 0.75,
            "labels": {"low": "Low Value", "medium": "Medium Value", "high": "High Value"},
        },
        "forecast": {"method": "moving_average", "window_months": 3, "horizon_months": 3},
    }


@pytest.fixture
def raw_customers():
    """Return valid synthetic prediction records."""
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "prediction_id": [11, 12, 13, 14, 15],
        "country": ["UK", "UK", "France", "UK", "France"],
        "cluster_id": [0, 0, 1, 1, 1],
        "segment_name": ["A", "A", "B", "B", "B"],
        "prediction_date": [date(2011, 9, 1)] * 5,
        "prediction_horizon_days": [90] * 5,
        "churn_probability": [0.1, 0.8, 0.6, 0.7, 0.9],
        "churn_threshold": [0.5] * 5,
        "churn_class": [0, 1, 1, 1, 1],
        "predicted_clv": [10., 20., 30., 40., 50.],
    })


@pytest.fixture
def customers(raw_customers, dashboard_settings):
    """Return the tiered synthetic population."""
    return ds.assign_value_tiers(raw_customers, dashboard_settings)[0]


@pytest.fixture
def revenue():
    """Return five months with two excluded boundary observations."""
    return pd.DataFrame({
        "month": pd.date_range("2011-01-01", periods=5, freq="MS"),
        "gross_revenue": [910., 110., 210., 310., 1010.],
        "return_value": [10.] * 5,
        "net_revenue": [900., 100., 200., 300., 1000.],
        "orders": [2, 1, 2, 3, 2],
        "purchased_units": [4, 2, 4, 6, 4],
    })


def test_value_tiers(raw_customers, dashboard_settings):
    before = raw_customers.copy(deep=True)
    frame, thresholds = ds.assign_value_tiers(raw_customers, dashboard_settings)
    assert thresholds == {"lower": 20., "upper": 40.}
    assert frame.value_tier.tolist() == [
        "Low Value", "Low Value", "Medium Value", "High Value", "High Value"
    ]
    pd.testing.assert_frame_equal(raw_customers, before)


def test_value_tier_ties_and_empty(raw_customers, dashboard_settings):
    frame, thresholds = ds.assign_value_tiers(
        raw_customers.assign(predicted_clv=10.), dashboard_settings
    )
    assert thresholds == {"lower": 10., "upper": 10.}
    assert frame.value_tier.eq("Low Value").all()
    empty, thresholds = ds.assign_value_tiers(raw_customers.iloc[:0], dashboard_settings)
    assert empty.empty and "value_tier" in empty and thresholds == {}


@pytest.mark.parametrize("lower,upper", [(0, .75), (.8, .2), (.25, 1)])
def test_invalid_quantiles(raw_customers, dashboard_settings, lower, upper):
    dashboard_settings["value_tiers"].update(lower_quantile=lower, upper_quantile=upper)
    with pytest.raises(ds.DashboardDataError):
        ds.assign_value_tiers(raw_customers, dashboard_settings)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_clv(raw_customers, dashboard_settings, value):
    raw_customers.loc[0, "predicted_clv"] = value
    with pytest.raises(ds.DashboardDataError):
        ds.assign_value_tiers(raw_customers, dashboard_settings)


def test_missing_clv(raw_customers, dashboard_settings):
    with pytest.raises(ds.DashboardDataError):
        ds.assign_value_tiers(raw_customers.drop(columns="predicted_clv"), dashboard_settings)


def test_validate_customer_data(raw_customers):
    ds.validate_customer_data(raw_customers)
    ds.validate_customer_data(raw_customers.iloc[:0])


@pytest.mark.parametrize("column,value", [
    ("customer_id", 2), ("prediction_id", 12), ("country", None),
    ("churn_probability", np.inf), ("churn_probability", -0.1),
    ("churn_probability", 1.1), ("churn_threshold", 0),
    ("churn_threshold", 1), ("predicted_clv", np.inf),
    ("churn_class", 2), ("churn_class", 1),
])
def test_invalid_customer_data(raw_customers, column, value):
    raw_customers.loc[0, column] = value
    with pytest.raises(ds.DashboardDataError):
        ds.validate_customer_data(raw_customers)


def test_missing_customer_column(raw_customers):
    with pytest.raises(ds.DashboardDataError):
        ds.validate_customer_data(raw_customers.drop(columns="country"))


def test_filter_options(customers, dashboard_settings):
    assert ds.get_filter_options(customers, dashboard_settings) == {
        "segments": ["A", "B"], "countries": ["France", "UK"],
        "value_tiers": ["Low Value", "Medium Value", "High Value"],
    }
    assert ds.get_filter_options(customers.iloc[:0], dashboard_settings) == {
        "segments": [], "countries": [], "value_tiers": [],
    }


@pytest.mark.parametrize("kwargs,ids", [
    ({}, [1, 2, 3, 4, 5]), ({"segments": ["A"]}, [1, 2]),
    ({"countries": ["France"]}, [3, 5]), ({"value_tiers": ["High Value"]}, [4, 5]),
    ({"segments": ["A", "B"]}, [1, 2, 3, 4, 5]),
    ({"segments": ["B"], "countries": ["UK"], "value_tiers": ["High Value"]}, [4]),
    ({"segments": []}, []), ({"countries": ["missing"]}, []),
])
def test_filters(customers, kwargs, ids):
    before = customers.copy(deep=True)
    result = ds.filter_customers(customers, **kwargs)
    assert result.customer_id.tolist() == ids
    assert result.value_tier.tolist() == before.loc[before.customer_id.isin(ids), "value_tier"].tolist()
    pd.testing.assert_frame_equal(customers, before)


def test_missing_filter_columns(customers, dashboard_settings):
    bad = customers.drop(columns="country")
    with pytest.raises(ds.DashboardDataError):
        ds.filter_customers(bad)
    with pytest.raises(ds.DashboardDataError):
        ds.get_filter_options(bad, dashboard_settings)


def test_customer_summary(customers):
    assert ds.summarize_customers(customers) == pytest.approx({
        "total_customers": 5, "predicted_churn": 4, "predicted_non_churn": 1,
        "churn_rate": .8, "mean_churn_probability": .62,
        "mean_predicted_clv": 30., "total_predicted_clv": 150.,
    })
    assert all(value == 0 for value in ds.summarize_customers(customers.iloc[:0]).values())


def test_segment_summary(customers):
    summary = ds.summarize_segments(customers).set_index("segment_name")
    assert summary.index.tolist() == ["B", "A"]
    assert summary.customers.to_dict() == {"A": 2, "B": 3}
    assert summary.predicted_churn.to_dict() == {"A": 1, "B": 3}
    assert summary.churn_rate.to_dict() == {"A": .5, "B": 1.}
    assert summary.customer_share.sum() == pytest.approx(1.)
    assert summary.total_predicted_clv.sum() == 150.
    assert ds.summarize_segments(customers.iloc[:0]).empty


def test_leaderboard(customers, dashboard_settings):
    before = customers.copy(deep=True)
    ranked = ds.build_churn_leaderboard(customers, dashboard_settings)
    assert ranked.customer_id.tolist() == [5, 4, 3, 2]
    assert ranked["rank"].tolist() == [1, 2, 3, 4]
    assert ranked.priority_score.tolist() == pytest.approx([45., 28., 18., 16.])
    pd.testing.assert_frame_equal(ranked, ds.build_churn_leaderboard(
        customers.sample(frac=1, random_state=42), dashboard_settings
    ))
    pd.testing.assert_frame_equal(customers, before)


@pytest.mark.parametrize("limit,expected", [(1, 1), (2, 2), (100, 4)])
def test_leaderboard_limit(customers, dashboard_settings, limit, expected):
    assert len(ds.build_churn_leaderboard(customers, dashboard_settings, limit)) == expected


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2"])
def test_invalid_leaderboard_limit(customers, dashboard_settings, limit):
    with pytest.raises(ds.DashboardDataError):
        ds.build_churn_leaderboard(customers, dashboard_settings, limit)


def test_leaderboard_tie_and_negative_clv(customers, dashboard_settings):
    tied = customers.iloc[3:].assign(predicted_clv=-10., churn_probability=.8)
    ranked = ds.build_churn_leaderboard(tied.iloc[::-1], dashboard_settings)
    assert ranked.customer_id.tolist() == [4, 5]
    assert ranked.priority_score.eq(0).all()


@pytest.mark.parametrize("column,value", [
    ("customer_id", 2), ("value_tier", "Unknown"), ("churn_class", 3),
    ("churn_probability", np.inf), ("churn_probability", -1.),
    ("predicted_clv", np.inf),
])
def test_invalid_leaderboard_data(customers, dashboard_settings, column, value):
    customers.loc[0, column] = value
    with pytest.raises(ds.DashboardDataError):
        ds.build_churn_leaderboard(customers, dashboard_settings)


def test_invalid_leaderboard_labels(customers, dashboard_settings):
    dashboard_settings["value_tiers"]["labels"]["high"] = "Low Value"
    with pytest.raises(ds.DashboardDataError):
        ds.build_churn_leaderboard(customers, dashboard_settings)


def test_leaderboard_summary(customers, dashboard_settings):
    summary = ds.summarize_churn_leaderboard(customers, dashboard_settings)
    assert summary == pytest.approx({
        "total_customers": 5, "total_at_risk": 4, "high_value_customers": 2,
        "high_value_at_risk": 2, "high_value_churn_rate": 1.,
        "high_value_at_risk_clv": 90., "total_at_risk_clv": 140.,
    })
    for population in (customers.iloc[:0], customers.iloc[:1]):
        assert ds.build_churn_leaderboard(population, dashboard_settings).empty
        assert ds.summarize_churn_leaderboard(population, dashboard_settings)["high_value_churn_rate"] == 0


def test_revenue_summary(revenue):
    summary = ds.summarize_revenue(revenue)
    assert summary == pytest.approx({
        "historical_months": 5, "gross_revenue": 2550., "return_value": 50.,
        "net_revenue": 2500., "orders": 10, "purchased_units": 20,
        "average_order_value": 255., "return_value_rate": 50/2550,
    })
    assert all(value == 0 for value in ds.summarize_revenue(revenue.iloc[:0]).values())
    with pytest.raises(ds.DashboardDataError):
        ds.summarize_revenue(revenue.drop(columns="orders"))


def test_recursive_forecast(revenue, dashboard_settings):
    before = revenue.copy(deep=True)
    history = ds.prepare_forecast_history(revenue)
    assert history.net_revenue.tolist() == [100., 200., 300.]
    forecast = ds.forecast_monthly_revenue(revenue, dashboard_settings)
    assert forecast.month.tolist() == pd.date_range("2011-05-01", periods=3, freq="MS").tolist()
    assert forecast.forecast_net_revenue.tolist() == pytest.approx([200., 700/3, 2200/9])
    modified = revenue.copy()
    modified.loc[[0, 4], "net_revenue"] = 999999.
    pd.testing.assert_frame_equal(forecast, ds.forecast_monthly_revenue(
        modified.sample(frac=1, random_state=42), dashboard_settings
    ))
    pd.testing.assert_frame_equal(revenue, before)


@pytest.mark.parametrize("key,value", [
    ("method", "invalid"), ("window_months", 0), ("window_months", -1),
    ("window_months", True), ("window_months", 1.5), ("window_months", 4),
    ("horizon_months", 0), ("horizon_months", False), ("horizon_months", 1.5),
])
def test_invalid_forecast_settings(revenue, dashboard_settings, key, value):
    dashboard_settings["forecast"][key] = value
    with pytest.raises(ds.DashboardDataError):
        ds.forecast_monthly_revenue(revenue, dashboard_settings)


@pytest.mark.parametrize("case", ["empty", "short", "gap", "duplicate", "nonfinite", "nat", "midmonth", "missing"])
def test_invalid_forecast_history(revenue, dashboard_settings, case):
    if case == "empty":
        revenue = revenue.iloc[:0]
    elif case == "short":
        revenue = revenue.iloc[:3]
    elif case == "gap":
        revenue = revenue.drop(index=2)
    elif case == "duplicate":
        revenue = pd.concat([revenue, revenue.iloc[:1]])
    elif case == "nonfinite":
        revenue.loc[2, "net_revenue"] = np.inf
    elif case == "nat":
        revenue.loc[2, "month"] = pd.NaT
    elif case == "midmonth":
        revenue.loc[2, "month"] = pd.Timestamp("2011-03-15")
    else:
        revenue = revenue.drop(columns="month")
    with pytest.raises(ds.DashboardDataError):
        ds.forecast_monthly_revenue(revenue, dashboard_settings)


def test_customer_query_read_only(raw_customers, dashboard_settings, monkeypatch):
    database = MagicMock()
    connection = database.engine.begin.return_value.__enter__.return_value
    reader = MagicMock(return_value=raw_customers.copy())
    monkeypatch.setattr(ds.pd, "read_sql_query", reader)
    cutoff = date(2011, 9, 1)
    frame, thresholds = ds.load_customer_snapshot(database, cutoff, dashboard_settings)
    assert len(frame) == 5 and thresholds["upper"] == 40.
    assert str(connection.execute.call_args.args[0]) == "SET TRANSACTION READ ONLY"
    assert reader.call_args.kwargs["params"] == {"prediction_date": cutoff}
    assert reader.call_args.args[1] is connection
    database.engine.begin.return_value.__exit__.assert_called_once()


def test_revenue_query_read_only(revenue, monkeypatch):
    database = MagicMock()
    connection = database.engine.begin.return_value.__enter__.return_value
    raw = revenue.drop(columns="net_revenue").assign(active_customers=1)
    raw.loc[0, "orders"] = 0
    monkeypatch.setattr(ds.pd, "read_sql_query", MagicMock(return_value=raw.iloc[::-1].copy()))
    result = ds.load_monthly_revenue(database)
    assert result.month.is_monotonic_increasing
    assert result.net_revenue.tolist() == revenue.net_revenue.tolist()
    assert result.average_order_value.iloc[0] == 0
    assert str(connection.execute.call_args.args[0]) == "SET TRANSACTION READ ONLY"
    database.engine.begin.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("loader", ["customer", "revenue"])
def test_database_failure_wrapped(monkeypatch, dashboard_settings, loader):
    database = MagicMock()
    monkeypatch.setattr(ds.pd, "read_sql_query", MagicMock(side_effect=RuntimeError("test failure")))
    with pytest.raises(ds.DashboardDataError) as error:
        if loader == "customer":
            ds.load_customer_snapshot(database, date(2011, 9, 1), dashboard_settings)
        else:
            ds.load_monthly_revenue(database)
    assert isinstance(error.value.__cause__, RuntimeError)
    database.engine.begin.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("case", ["duplicate", "nonfinite"])
def test_invalid_revenue_query_result(revenue, monkeypatch, case):
    if case == "duplicate":
        revenue = pd.concat([revenue, revenue.iloc[:1]])
    else:
        revenue.loc[0, "gross_revenue"] = np.inf
    monkeypatch.setattr(ds.pd, "read_sql_query", MagicMock(return_value=revenue.copy()))
    with pytest.raises(ds.DashboardDataError):
        ds.load_monthly_revenue(MagicMock())
