"""Tests for reusable exploratory analysis functions."""

import numpy as np
import pandas as pd
import pytest

from src.data import eda


@pytest.fixture
def sales():
    """Small dataset with repeated orders, anonymous sales and returns."""
    df = pd.DataFrame({
        "invoice": ["1", "1", "2", "C3", "4", "5", "C6"],
        "stock_code": ["A", "B", "A", "A", "B", "B", "C"],
        "description": ["Alpha", "Beta", "Alpha", "Alpha", "Beta", "Beta", "Gamma"],
        "quantity": [2, 1, 3, -1, 2, 1, -1],
        "price": [10., 5., 10., 10., 5., 5., 7.],
        "customer_id": pd.array([1, 1, 1, 1, 2, None, 3], dtype="Int64"),
        "country": ["UK", "UK", "UK", "UK", "France", "France", "Spain"],
        "invoice_date": pd.to_datetime(["2010-01-01", "2010-01-01", "2010-02-01", "2010-02-02", "2010-03-01", "2010-03-02", "2010-04-01"]),
        "transaction_type": ["purchase", "purchase", "purchase", "return", "purchase", "purchase", "return"],
    })
    df["transaction_value"] = df.quantity * df.price
    return df


def test_overview(sales):
    row = eda.dataset_overview(sales).set_index("column").loc["customer_id"]
    assert row.missing_count == 1
    assert row.missing_percentage == pytest.approx(100 / 7)
    assert row.unique_values == 3


def test_empty_overview():
    with pytest.raises(ValueError, match="empty dataset"):
        eda.dataset_overview(pd.DataFrame())


def test_univariate(sales):
    result = eda.univariate_analysis(sales)
    assert result.loc["quantity", "count"] == 7
    assert result.loc["price", "mean"] == pytest.approx(sales.price.mean())
    assert result.loc["price", "variance"] == pytest.approx(sales.price.var())
    assert {"skewness", "kurtosis", "99%"} <= set(result.columns)


def test_revenue(sales):
    result = eda.calculate_revenue_summary(sales)
    assert result == pytest.approx({
        "gross_revenue": 70, "return_value": 17, "net_revenue": 53,
        "total_orders": 4, "purchased_units": 9, "returned_units": 2,
        "average_order_value": 17.5, "unit_return_rate": 2 / 9,
        "identified_customers": 2,
    })


def test_returns_only_revenue(sales):
    result = eda.calculate_revenue_summary(sales[sales.transaction_type == "return"])
    assert result["net_revenue"] == -17
    assert result["average_order_value"] == 0
    assert result["unit_return_rate"] == 0


def test_customer_behavior(sales):
    result = eda.customer_behavior_analysis(sales).set_index("customer_id")
    assert set(result.index) == {1, 2}
    first = result.loc[1]
    assert first.purchase_frequency == 2
    assert first.gross_spending == 55
    assert first.net_spending == 45
    assert first.total_units == 6
    assert first.unique_products == 2
    assert first.average_order_value == 27.5
    assert first.average_basket_size == 3
    assert first.return_rate == pytest.approx(1 / 6)
    assert first.observed_lifetime_days == 31
    assert bool(first.is_repeat_customer)
    assert result.loc[2, "return_value"] == 0
    assert not bool(result.loc[2, "is_repeat_customer"])


def test_monthly(sales):
    result = eda.monthly_analysis(sales).set_index("month")
    assert len(result) == 4
    assert result.index.is_monotonic_increasing
    assert result.loc["2010-01-01", "orders"] == 1
    assert result.loc["2010-02-01", "net_revenue"] == 20
    assert result.loc["2010-04-01", "net_revenue"] == -7
    assert result.loc["2010-04-01", "average_order_value"] == 0
    assert result.net_revenue.sum() == 53
    assert "month" not in sales.columns


def test_country(sales):
    result = eda.country_analysis(sales).set_index("country")
    assert result.index[0] == "UK"
    assert result.loc["UK", "gross_revenue"] == 55
    assert result.loc["France", "customers"] == 1
    assert result.loc["Spain", "net_revenue"] == -7
    assert result.revenue_share_percentage.sum() == pytest.approx(100)


def test_country_no_sales(sales):
    result = eda.country_analysis(sales[sales.transaction_type == "return"])
    assert (result.revenue_share_percentage == 0).all()


def test_products(sales):
    result = eda.product_analysis(sales).set_index("stock_code")
    assert result.index[0] == "A"
    assert result.loc["A", "gross_revenue"] == 50
    assert result.loc["A", "net_revenue"] == 40
    assert result.loc["A", "return_rate"] == pytest.approx(0.2)
    assert result.loc["C", "net_revenue"] == -7
    assert pd.isna(result.loc["C", "return_rate"])


def test_seasonality(sales):
    result = eda.seasonal_analysis(sales).set_index("calendar_month")
    assert set(result.index) == {2, 3}
    assert result.loc[2, "average_net_revenue"] == 20
    assert result.loc[3, "observed_months"] == 1


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlation(method):
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 3, 2, 1]})
    result = eda.correlation_analysis(df, list(df.columns), method)
    assert result.loc["a", "b"] == pytest.approx(1)
    assert result.loc["a", "c"] == pytest.approx(-1)


def test_invalid_correlation():
    with pytest.raises(ValueError, match="pearson or spearman"):
        eda.correlation_analysis(pd.DataFrame(), [], "invalid")


@pytest.mark.parametrize("data,columns,message", [
    ({"a": [1, 2, 3]}, ["a"], "at least two"),
    ({"a": [1, 2], "b": [2, 3]}, ["a", "b"], "Insufficient observations"),
    ({"a": [1, 1, 1], "b": [1, 2, 3]}, ["a", "b"], "Constant VIF"),
])
def test_invalid_vif(data, columns, message):
    with pytest.raises(ValueError, match=message):
        eda.calculate_vif(pd.DataFrame(data), columns)


@pytest.mark.parametrize("target,interpretation", [(1.0, "Low"), (6.0, "Moderate"), (12.0, "High")])
def test_vif_levels(target, interpretation, monkeypatch):
    monkeypatch.setattr(eda, "load_config", lambda: {"eda": {"vif": {"warning_threshold": 5, "high_threshold": 10}}})
    x = np.array([-1., -1., 1., 1.])
    z = np.array([-1., 1., -1., 1.])
    y = np.sqrt(1 - 1 / target) * x + np.sqrt(1 / target) * z
    result = eda.calculate_vif(pd.DataFrame({"x": x, "y": y}), ["x", "y"])
    assert result.vif.to_numpy() == pytest.approx([target, target])
    assert result.interpretation.str.startswith(interpretation).all()


def test_workflow_failure(monkeypatch):
    def fail(_):
        raise FileNotFoundError("Missing test data")
    monkeypatch.setattr(eda, "configure_logging", lambda: None)
    monkeypatch.setattr(eda, "load_interim_dataset", fail)
    with pytest.raises(FileNotFoundError, match="Missing test data"):
        eda.run_eda()
