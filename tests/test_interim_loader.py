"""Tests for intermediate transaction loading and validation."""

import numpy as np
import pandas as pd
import pytest

from src.data import interim_loader as loader


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Create valid purchase and return records."""
    df = pd.DataFrame({
        "invoice": ["10001", "C10002"],
        "stock_code": ["85123A", "85123A"],
        "description": ["Product A", "Product A"],
        "quantity": [4, -1],
        "invoice_date": pd.to_datetime(["2010-01-01", "2010-01-02"]),
        "price": [10.0, 10.0],
        "customer_id": [12345, 12345],
        "country": ["United Kingdom", "United Kingdom"],
        "transaction_type": ["purchase", "return"],
        "transaction_value": [40.0, -10.0],
        "is_administrative": [False, False],
        "is_voucher": [False, False],
        "requires_review": [False, False],
        "is_cancellation": [False, True],
        "has_customer_id": [True, True],
        "is_valid_price": [True, True],
        "is_quantity_outlier": [False, False],
        "is_price_outlier": [False, False],
        "is_statistical_outlier": [False, False],
    })
    return df.astype(loader.COLUMN_TYPES)


@pytest.mark.parametrize("name", ["master_transactions", "customer_transactions", "product_transactions"])
def test_valid_dataset(transactions, name):
    loader.validate_interim_dataset(transactions, name)


@pytest.mark.parametrize("column,value,message", [
    ("transaction_value", 999.0, "Incorrect transaction monetary values"),
    ("price", np.inf, "Non-finite numeric values"),
    ("has_customer_id", False, "Customer identification flags"),
    ("transaction_type", "administrative", "Invalid transaction types"),
    ("is_administrative", True, "Ineligible records"),
    ("is_voucher", True, "Ineligible records"),
    ("requires_review", True, "Ineligible records"),
])
def test_invalid_values(transactions, column, value, message):
    transactions.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        loader.validate_interim_dataset(transactions, "customer_transactions")


@pytest.mark.parametrize("row,quantity,message", [(0, -4, "Purchase quantities"), (1, 1, "Return quantities")])
def test_quantity_sign(transactions, row, quantity, message):
    transactions.loc[row, "quantity"] = quantity
    transactions.loc[row, "transaction_value"] = quantity * transactions.loc[row, "price"]
    with pytest.raises(ValueError, match=message):
        loader.validate_interim_dataset(transactions, "product_transactions")


def test_nonpositive_price(transactions):
    transactions.loc[0, ["price", "transaction_value"]] = 0.0
    with pytest.raises(ValueError, match="Non-positive prices"):
        loader.validate_interim_dataset(transactions, "product_transactions")


def test_anonymous_product_allowed(transactions):
    transactions.loc[0, "customer_id"] = pd.NA
    transactions.loc[0, "has_customer_id"] = False
    loader.validate_interim_dataset(transactions, "product_transactions")
    with pytest.raises(ValueError, match="missing customer IDs"):
        loader.validate_interim_dataset(transactions, "customer_transactions")


def test_unsorted_dates(transactions):
    with pytest.raises(ValueError, match="chronologically ordered"):
        loader.validate_interim_dataset(transactions.iloc[::-1], "product_transactions")


def test_invalid_date_type(transactions):
    transactions["invoice_date"] = transactions["invoice_date"].astype(str)
    with pytest.raises(ValueError, match="datetime values"):
        loader.validate_interim_dataset(transactions, "product_transactions")


@pytest.mark.parametrize("kind", ["empty", "missing_column", "null_invoice"])
def test_invalid_schema(transactions, kind):
    if kind == "empty":
        transactions = transactions.iloc[:0]
    elif kind == "missing_column":
        transactions = transactions.drop(columns="price")
    else:
        transactions.loc[0, "invoice"] = pd.NA
    with pytest.raises(ValueError):
        loader.validate_interim_dataset(transactions, "product_transactions")


def test_unsupported_dataset(transactions):
    with pytest.raises(ValueError, match="Unsupported dataset"):
        loader.validate_interim_dataset(transactions, "unknown")
    with pytest.raises(ValueError, match="Unsupported dataset"):
        loader.load_interim_dataset("unknown")


@pytest.fixture
def csv_path(tmp_path, monkeypatch):
    """Redirect configured loading to an isolated temporary directory."""
    monkeypatch.setattr(loader, "get_project_path", lambda _: tmp_path)
    monkeypatch.setattr(loader, "load_config", lambda: {
        "paths": {"interim_data": "unused"},
        "cleaning": {"output": {"product_transactions": "sample.csv"}},
    })
    return tmp_path / "sample.csv"


def test_load_csv(transactions, csv_path):
    transactions.to_csv(csv_path, index=False)
    result = loader.load_interim_dataset("product_transactions")
    pd.testing.assert_frame_equal(result, transactions)


def test_missing_csv(csv_path):
    with pytest.raises(FileNotFoundError):
        loader.load_interim_dataset("product_transactions")


def test_csv_missing_date(transactions, csv_path):
    transactions.drop(columns="invoice_date").to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Missing required column: invoice_date"):
        loader.load_interim_dataset("product_transactions")
