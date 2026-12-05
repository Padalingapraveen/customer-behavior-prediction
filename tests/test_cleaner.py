"""Unit and integration tests for transaction cleaning."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data import cleaner
from src.data.cleaner import (
    classify_transactions,
    clean_dataset,
    create_analysis_datasets,
    flag_outliers,
    recover_descriptions,
    remove_duplicates,
    save_cleaned_datasets,
)
from src.data.loader import standardize_data
from src.utils.config import load_config


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def settings() -> dict[str, Any]:
    """Return the configured cleaning settings."""

    return load_config()["cleaning"]


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Create representative retail transaction records."""

    return standardize_data(
        pd.DataFrame(
            {
                "Invoice": [
                    "10001",
                    "10002",
                    "10003",
                    "10004",
                    "C10005",
                    "10006",
                ],
                "StockCode": [
                    "85123A",
                    "85123A",
                    "22423",
                    "22423",
                    "85123A",
                    "22423",
                ],
                "Description": [
                    "Product A",
                    None,
                    "Product B",
                    "Product B",
                    "Product A",
                    "Product B",
                ],
                "Quantity": [2, 3, 4, 5, -1, 6],
                "InvoiceDate": pd.date_range(
                    "2010-01-01",
                    periods=6,
                    freq="D",
                ),
                "Price": [
                    10.0,
                    10.0,
                    5.0,
                    5.0,
                    10.0,
                    5.0,
                ],
                "Customer ID": [
                    12345,
                    12345,
                    12346,
                    None,
                    12345,
                    12347,
                ],
                "Country": [
                    "United Kingdom"
                ] * 6,
            }
        )
    )


@pytest.fixture
def classified_data(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Return classified transaction records."""

    return classify_transactions(
        transactions,
        settings,
    )


# ============================================================
# Duplicate Handling Tests
# ============================================================


def test_remove_exact_duplicates(
    transactions: pd.DataFrame,
) -> None:
    """Remove completely identical transaction rows."""

    duplicate_data = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True,
    )

    result = remove_duplicates(duplicate_data)

    assert len(result) == len(transactions)
    assert result.duplicated().sum() == 0


def test_preserve_distinct_invoice_lines(
    transactions: pd.DataFrame,
) -> None:
    """Preserve repeated products with different quantities."""

    repeated = transactions.iloc[[0]].copy()
    repeated["quantity"] = 100

    combined = pd.concat(
        [transactions, repeated],
        ignore_index=True,
    )

    result = remove_duplicates(combined)

    assert len(result) == len(transactions) + 1


def test_duplicate_removal_preserves_input(
    transactions: pd.DataFrame,
) -> None:
    """Ensure duplicate removal does not modify its input."""

    original = transactions.copy(deep=True)

    remove_duplicates(transactions)

    pd.testing.assert_frame_equal(
        transactions,
        original,
    )


def test_dataset_without_duplicates(
    transactions: pd.DataFrame,
) -> None:
    """Preserve all records when duplicates are absent."""

    result = remove_duplicates(transactions)

    assert len(result) == len(transactions)


# ============================================================
# Transaction Classification Tests
# ============================================================


def test_purchase_classification(
    classified_data: pd.DataFrame,
) -> None:
    """Classify positive merchandise transactions as purchases."""

    assert (
        classified_data.loc[0, "transaction_type"]
        == "purchase"
    )


def test_return_classification(
    classified_data: pd.DataFrame,
) -> None:
    """Classify cancellation-prefixed negative quantities."""

    assert (
        classified_data.loc[4, "transaction_type"]
        == "return"
    )

    assert bool(
        classified_data.loc[4, "is_cancellation"]
    )


def test_inventory_adjustment_classification(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Classify negative non-cancellation merchandise quantities."""

    transactions.loc[0, "quantity"] = -5

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "inventory_adjustment"
    )

    assert bool(
        result.loc[0, "requires_review"]
    )


@pytest.mark.parametrize(
    "code",
    [
        "POST",
        "DOT",
        "M",
        "m",
        "C2",
        "BANK CHARGES",
        "ADJUST",
        "ADJUST2",
        "AMAZONFEE",
        "CRUK",
        "B",
        "S",
        "TEST001",
        "TEST002",
    ],
)
def test_administrative_stock_codes(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
    code: str,
) -> None:
    """Identify configured administrative stock codes."""

    transactions.loc[0, "stock_code"] = code

    result = classify_transactions(
        transactions,
        settings,
    )

    assert bool(
        result.loc[0, "is_administrative"]
    )

    assert (
        result.loc[0, "transaction_type"]
        == "administrative"
    )


def test_discount_classification(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Preserve discount transactions as a distinct class."""

    transactions.loc[0, "stock_code"] = "D"

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "discount"
    )

    assert bool(
        result.loc[0, "is_administrative"]
    )


@pytest.mark.parametrize(
    "code",
    [
        "gift_0001_20",
        "GIFT_0001_50",
    ],
)
def test_voucher_classification(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
    code: str,
) -> None:
    """Identify gift vouchers regardless of letter case."""

    transactions.loc[0, "stock_code"] = code

    result = classify_transactions(
        transactions,
        settings,
    )

    assert bool(result.loc[0, "is_voucher"])

    assert (
        result.loc[0, "transaction_type"]
        == "voucher"
    )


@pytest.mark.parametrize(
    "code",
    ["DCGS0058", "PADS", "SP1002"],
)
def test_preserve_nonstandard_products(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
    code: str,
) -> None:
    """Retain legitimate non-standard merchandise codes."""

    transactions.loc[0, "stock_code"] = code

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "purchase"
    )


@pytest.mark.parametrize(
    "code",
    ["C3", "GIFT"],
)
def test_unresolved_stock_codes(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
    code: str,
) -> None:
    """Preserve ambiguous codes for manual review."""

    transactions.loc[0, "stock_code"] = code

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "requires_review"
    )

    assert bool(
        result.loc[0, "requires_review"]
    )


@pytest.mark.parametrize(
    "price",
    [0.0, -10.0],
)
def test_invalid_price_classification(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
    price: float,
) -> None:
    """Identify zero and negative merchandise prices."""

    transactions.loc[0, "price"] = price

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "invalid_price"
    )

    assert not bool(
        result.loc[0, "is_valid_price"]
    )


def test_zero_quantity_classification(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Identify transactions with zero quantity."""

    transactions.loc[0, "quantity"] = 0

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "zero_quantity"
    )


def test_inconsistent_cancellation(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Flag positive-quantity cancellations for review."""

    transactions.loc[0, "invoice"] = "C10001"

    result = classify_transactions(
        transactions,
        settings,
    )

    assert (
        result.loc[0, "transaction_type"]
        == "requires_review"
    )


def test_missing_customer_id_flag(
    classified_data: pd.DataFrame,
) -> None:
    """Identify anonymous transactions correctly."""

    assert not bool(
        classified_data.loc[3, "has_customer_id"]
    )


def test_purchase_transaction_value(
    classified_data: pd.DataFrame,
) -> None:
    """Calculate positive purchase monetary value."""

    assert (
        classified_data.loc[0, "transaction_value"]
        == 20.0
    )


def test_return_transaction_value(
    classified_data: pd.DataFrame,
) -> None:
    """Preserve negative return monetary value."""

    assert (
        classified_data.loc[4, "transaction_value"]
        == -10.0
    )


def test_classification_preserves_records(
    classified_data: pd.DataFrame,
    transactions: pd.DataFrame,
) -> None:
    """Ensure classification does not remove transactions."""

    assert len(classified_data) == len(transactions)


# ============================================================
# Description Recovery Tests
# ============================================================


def test_recover_missing_description(
    classified_data: pd.DataFrame,
) -> None:
    """Recover a description from an earlier purchase."""

    result = recover_descriptions(classified_data)

    assert result.loc[1, "description"] == "Product A"


def test_description_without_mapping(
    classified_data: pd.DataFrame,
) -> None:
    """Preserve missing descriptions when no mapping exists."""

    classified_data.loc[1, "stock_code"] = "UNKNOWN"

    result = recover_descriptions(classified_data)

    assert pd.isna(result.loc[1, "description"])


def test_prevent_future_description_leakage(
    classified_data: pd.DataFrame,
) -> None:
    """Prevent future descriptions from filling earlier records."""

    classified_data.loc[0, "description"] = pd.NA
    classified_data.loc[1, "description"] = "Future Product"

    result = recover_descriptions(classified_data)

    assert pd.isna(result.loc[0, "description"])


def test_prevent_same_timestamp_recovery(
    classified_data: pd.DataFrame,
) -> None:
    """Require description information from an earlier timestamp."""

    classified_data.loc[1, "invoice_date"] = (
        classified_data.loc[0, "invoice_date"]
    )

    result = recover_descriptions(classified_data)

    assert pd.isna(result.loc[1, "description"])


def test_preserve_existing_description(
    classified_data: pd.DataFrame,
) -> None:
    """Do not overwrite existing product descriptions."""

    result = recover_descriptions(classified_data)

    assert result.loc[0, "description"] == "Product A"


def test_description_recovery_without_missing_values(
    classified_data: pd.DataFrame,
) -> None:
    """Handle datasets with complete descriptions."""

    classified_data.loc[1, "description"] = "Product A"

    result = recover_descriptions(classified_data)

    assert result["description"].isna().sum() == 0


def test_description_recovery_without_known_values(
    classified_data: pd.DataFrame,
) -> None:
    """Handle datasets without available description mappings."""

    classified_data["description"] = pd.Series(
        pd.NA,
        index=classified_data.index,
        dtype="string",
    )

    result = recover_descriptions(classified_data)

    assert result["description"].isna().all()


# ============================================================
# Outlier Detection Tests
# ============================================================


def test_quantity_outlier_detection(
    classified_data: pd.DataFrame,
) -> None:
    """Flag an unusually large purchase quantity."""

    classified_data.loc[5, "quantity"] = 10000

    result = flag_outliers(
        classified_data,
        multiplier=1.5,
    )

    assert bool(
        result.loc[5, "is_quantity_outlier"]
    )


def test_price_outlier_detection(
    classified_data: pd.DataFrame,
) -> None:
    """Flag an unusually large purchase price."""

    classified_data.loc[5, "price"] = 10000.0

    result = flag_outliers(
        classified_data,
        multiplier=1.5,
    )

    assert bool(
        result.loc[5, "is_price_outlier"]
    )


def test_preserve_wholesale_outliers(
    classified_data: pd.DataFrame,
) -> None:
    """Flag large orders without deleting their records."""

    classified_data.loc[5, "quantity"] = 10000

    result = flag_outliers(
        classified_data,
        multiplier=1.5,
    )

    assert len(result) == len(classified_data)
    assert result.loc[5, "quantity"] == 10000


def test_returns_not_flagged_as_purchase_outliers(
    classified_data: pd.DataFrame,
) -> None:
    """Exclude returns from purchase-based IQR detection."""

    classified_data.loc[4, "quantity"] = -10000

    result = flag_outliers(
        classified_data,
        multiplier=1.5,
    )

    assert not bool(
        result.loc[4, "is_quantity_outlier"]
    )


@pytest.mark.parametrize(
    "multiplier",
    [0.0, -1.5],
)
def test_invalid_iqr_multiplier(
    classified_data: pd.DataFrame,
    multiplier: float,
) -> None:
    """Reject non-positive IQR multipliers."""

    with pytest.raises(
        ValueError,
        match="IQR multiplier must be positive",
    ):
        flag_outliers(
            classified_data,
            multiplier,
        )


def test_outliers_without_purchases(
    classified_data: pd.DataFrame,
) -> None:
    """Handle datasets containing no purchases."""

    classified_data["transaction_type"] = "return"

    result = flag_outliers(
        classified_data,
        multiplier=1.5,
    )

    assert not result["is_statistical_outlier"].any()


def test_combined_outlier_flag(
    classified_data: pd.DataFrame,
) -> None:
    """Combine price and quantity outlier indicators."""

    classified_data.loc[5, "quantity"] = 10000
    classified_data.loc[5, "price"] = 10000.0

    result = flag_outliers(
        classified_data,
        multiplier=1.5,
    )

    expected = (
        result["is_quantity_outlier"]
        | result["is_price_outlier"]
    )

    pd.testing.assert_series_equal(
        result["is_statistical_outlier"],
        expected,
        check_names=False,
    )


# ============================================================
# Analysis Dataset Tests
# ============================================================


def test_customer_dataset_excludes_missing_ids(
    classified_data: pd.DataFrame,
) -> None:
    """Exclude anonymous transactions from customer analysis."""

    customer_data, _ = create_analysis_datasets(
        classified_data
    )

    assert customer_data["customer_id"].notna().all()


def test_product_dataset_preserves_missing_ids(
    classified_data: pd.DataFrame,
) -> None:
    """Preserve eligible anonymous merchandise transactions."""

    _, product_data = create_analysis_datasets(
        classified_data
    )

    assert product_data["customer_id"].isna().sum() == 1


def test_customer_dataset_is_product_subset(
    classified_data: pd.DataFrame,
) -> None:
    """Ensure customer transactions form a product-data subset."""

    customer_data, product_data = (
        create_analysis_datasets(classified_data)
    )

    expected = product_data.loc[
        product_data["customer_id"].notna()
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        customer_data,
        expected,
    )


def test_analysis_datasets_exclude_administration(
    transactions: pd.DataFrame,
    settings: dict[str, Any],
) -> None:
    """Exclude administrative records from merchandise datasets."""

    transactions.loc[0, "stock_code"] = "POST"

    classified = classify_transactions(
        transactions,
        settings,
    )

    customer_data, product_data = (
        create_analysis_datasets(classified)
    )

    assert not customer_data["is_administrative"].any()
    assert not product_data["is_administrative"].any()


def test_analysis_datasets_preserve_returns(
    classified_data: pd.DataFrame,
) -> None:
    """Retain eligible returns for downstream return analysis."""

    customer_data, product_data = (
        create_analysis_datasets(classified_data)
    )

    assert customer_data["transaction_type"].eq(
        "return"
    ).any()

    assert product_data["transaction_type"].eq(
        "return"
    ).any()


# ============================================================
# Complete Cleaning Pipeline Tests
# ============================================================


def test_clean_dataset(
    transactions: pd.DataFrame,
) -> None:
    """Execute the complete cleaning workflow."""

    master, customer, product, summary = (
        clean_dataset(transactions)
    )

    assert len(master) == 6
    assert len(customer) == 5
    assert len(product) == 6

    assert summary["purchase_records"] == 5
    assert summary["return_records"] == 1
    assert summary["descriptions_recovered"] == 1


def test_clean_empty_dataset() -> None:
    """Reject empty datasets."""

    with pytest.raises(
        ValueError,
        match="Cannot clean an empty dataset",
    ):
        clean_dataset(pd.DataFrame())


def test_cleaning_summary_reconciliation(
    transactions: pd.DataFrame,
) -> None:
    """Verify raw, removed and retained record counts."""

    combined = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True,
    )

    master, customer, product, summary = (
        clean_dataset(combined)
    )

    assert summary["raw_records"] == (
        summary["master_records"]
        + summary["duplicates_removed"]
    )

    assert summary["master_records"] == len(master)
    assert summary["customer_records"] == len(customer)
    assert summary["product_records"] == len(product)


def test_cleaning_chronological_order(
    transactions: pd.DataFrame,
) -> None:
    """Ensure cleaned records are chronologically ordered."""

    shuffled = transactions.iloc[::-1]

    master, customer, product, _ = (
        clean_dataset(shuffled)
    )

    assert master["invoice_date"].is_monotonic_increasing
    assert customer["invoice_date"].is_monotonic_increasing
    assert product["invoice_date"].is_monotonic_increasing


def test_cleaning_preserves_original_data(
    transactions: pd.DataFrame,
) -> None:
    """Ensure the complete cleaner does not modify raw input."""

    original = transactions.copy(deep=True)

    clean_dataset(transactions)

    pd.testing.assert_frame_equal(
        transactions,
        original,
    )


def test_cleaning_reproducibility(
    transactions: pd.DataFrame,
) -> None:
    """Verify identical inputs produce identical outputs."""

    first = clean_dataset(transactions)
    second = clean_dataset(transactions)

    for index in range(3):
        pd.testing.assert_frame_equal(
            first[index],
            second[index],
        )

    assert first[3] == second[3]


def test_disable_duplicate_removal(
    transactions: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Respect the configured duplicate-removal option."""

    config = load_config()

    config["cleaning"]["remove_exact_duplicates"] = False

    monkeypatch.setattr(
        cleaner,
        "load_config",
        lambda: config,
    )

    combined = pd.concat(
        [transactions, transactions.iloc[[0]]],
        ignore_index=True,
    )

    master, _, _, summary = clean_dataset(combined)

    assert len(master) == len(combined)
    assert summary["duplicates_removed"] == 0


# ============================================================
# Output Storage Tests
# ============================================================


def test_save_cleaned_datasets(
    transactions: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save all required cleaned datasets to a temporary directory."""

    config = load_config()

    config["paths"]["interim_data"] = str(tmp_path)

    monkeypatch.setattr(
        cleaner,
        "load_config",
        lambda: config,
    )

    master, customer, product, summary = (
        clean_dataset(transactions)
    )

    save_cleaned_datasets(
        master,
        customer,
        product,
        summary,
    )

    expected_files = [
        "master_transactions.csv",
        "customer_transactions.csv",
        "product_transactions.csv",
        "cleaning_summary.csv",
    ]

    for filename in expected_files:
        assert (tmp_path / filename).is_file()

    saved_master = pd.read_csv(
        tmp_path / "master_transactions.csv"
    )

    saved_customer = pd.read_csv(
        tmp_path / "customer_transactions.csv"
    )

    saved_product = pd.read_csv(
        tmp_path / "product_transactions.csv"
    )

    saved_summary = pd.read_csv(
        tmp_path / "cleaning_summary.csv"
    )

    assert len(saved_master) == len(master)
    assert len(saved_customer) == len(customer)
    assert len(saved_product) == len(product)
    assert len(saved_summary) == len(summary)

    assert list(saved_summary.columns) == [
        "metric",
        "value",
    ]