"""Unit tests for configuration, loading and dataset validation."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data import loader
from src.data.loader import (
    COLUMN_MAPPING,
    load_dataset,
    standardize_data,
)
from src.data.validator import (
    inspect_dataset,
    validate_dataset,
)
from src.utils.config import (
    PROJECT_ROOT,
    get_project_path,
    load_config,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def raw_data() -> pd.DataFrame:
    """Create a small sample of original transaction records."""

    return pd.DataFrame(
        {
            "Invoice": [
                "10001",
                "10002",
                "10003",
                "C10004",
            ],
            "StockCode": [
                "A001",
                "A002",
                "A003",
                "A001",
            ],
            "Description": [
                "Product A",
                "Product B",
                "Product C",
                "Product A",
            ],
            "Quantity": [2, 3, 1, -1],
            "InvoiceDate": [
                "2010-01-01 10:00:00",
                "2010-02-01 11:00:00",
                "2010-03-01 12:00:00",
                "2010-04-01 13:00:00",
            ],
            "Price": [10.0, 20.0, 30.0, 10.0],
            "Customer ID": [
                12345,
                12346,
                12347,
                12345,
            ],
            "Country": [
                "United Kingdom",
                "France",
                "Germany",
                "United Kingdom",
            ],
        }
    )


@pytest.fixture
def valid_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Return standardized and valid transaction records."""

    return standardize_data(raw_data)


@pytest.fixture
def workbook_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Configure the loader to use a temporary workbook."""

    config = load_config()

    config["paths"]["raw_data"] = str(tmp_path)
    config["dataset"]["filename"] = "test_retail.xlsx"

    monkeypatch.setattr(
        loader,
        "load_config",
        lambda: config,
    )

    return config


# ============================================================
# Configuration Tests
# ============================================================


def test_load_config() -> None:
    """Verify that the actual YAML configuration loads."""

    config = load_config()

    assert config["dataset"]["uci_id"] == 502
    assert config["project"]["random_seed"] == 42
    assert "validation" in config


def test_missing_config_file(tmp_path: Path) -> None:
    """Reject a nonexistent configuration file."""

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_invalid_config_structure(tmp_path: Path) -> None:
    """Reject YAML that is not a mapping."""

    path = tmp_path / "invalid.yaml"
    path.write_text("- invalid", encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(path)


def test_missing_config_section(tmp_path: Path) -> None:
    """Reject configuration with missing required sections."""

    path = tmp_path / "invalid.yaml"
    path.write_text("project: {}", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Missing configuration section",
    ):
        load_config(path)


def test_project_path_resolution() -> None:
    """Verify that paths resolve relative to the project root."""

    assert get_project_path("data/raw") == (
        PROJECT_ROOT / "data" / "raw"
    )


# ============================================================
# Data Standardization Tests
# ============================================================


def test_standardize_columns(
    raw_data: pd.DataFrame,
) -> None:
    """Verify standardized column names."""

    result = standardize_data(raw_data)

    assert list(result.columns) == list(
        COLUMN_MAPPING.values()
    )


def test_standardize_numeric_types(
    raw_data: pd.DataFrame,
) -> None:
    """Verify numeric and nullable integer data types."""

    result = standardize_data(raw_data)

    assert pd.api.types.is_numeric_dtype(
        result["quantity"]
    )

    assert pd.api.types.is_numeric_dtype(
        result["price"]
    )

    assert str(result["customer_id"].dtype) == "Int64"


def test_standardize_datetime(
    raw_data: pd.DataFrame,
) -> None:
    """Verify invoice date conversion."""

    result = standardize_data(raw_data)

    assert pd.api.types.is_datetime64_any_dtype(
        result["invoice_date"]
    )


def test_preserve_missing_customer_id(
    raw_data: pd.DataFrame,
) -> None:
    """Ensure missing customer IDs are preserved."""

    raw_data.loc[0, "Customer ID"] = None

    result = standardize_data(raw_data)

    assert result["customer_id"].isna().sum() == 1


def test_preserve_negative_quantity(
    raw_data: pd.DataFrame,
) -> None:
    """Ensure returns remain available for cleaning."""

    result = standardize_data(raw_data)

    assert (result["quantity"] < 0).sum() == 1


def test_invalid_numeric_value(
    raw_data: pd.DataFrame,
) -> None:
    """Reject invalid numeric values."""

    raw_data["Quantity"] = raw_data["Quantity"].astype(
        "object"
    )
    raw_data.loc[0, "Quantity"] = "invalid"

    with pytest.raises(ValueError):
        standardize_data(raw_data)


def test_invalid_date_value(
    raw_data: pd.DataFrame,
) -> None:
    """Reject invalid transaction dates."""

    raw_data.loc[0, "InvoiceDate"] = "invalid-date"

    with pytest.raises(ValueError):
        standardize_data(raw_data)


def test_standardization_preserves_original(
    raw_data: pd.DataFrame,
) -> None:
    """Ensure the original DataFrame is not modified."""

    original = raw_data.copy(deep=True)

    standardize_data(raw_data)

    pd.testing.assert_frame_equal(
        raw_data,
        original,
    )


# ============================================================
# Dataset Loader Tests
# ============================================================


def test_missing_dataset(
    workbook_config: dict[str, Any],
) -> None:
    """Reject a missing Excel workbook."""

    with pytest.raises(
        FileNotFoundError,
        match="Dataset not found",
    ):
        load_dataset()


def test_missing_worksheet(
    tmp_path: Path,
    raw_data: pd.DataFrame,
    workbook_config: dict[str, Any],
) -> None:
    """Reject a workbook missing a required worksheet."""

    path = tmp_path / "test_retail.xlsx"

    raw_data.to_excel(
        path,
        sheet_name="Year 2009-2010",
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Missing worksheets",
    ):
        load_dataset()


def test_missing_workbook_column(
    tmp_path: Path,
    raw_data: pd.DataFrame,
    workbook_config: dict[str, Any],
) -> None:
    """Reject a worksheet missing a required column."""

    path = tmp_path / "test_retail.xlsx"

    invalid_data = raw_data.drop(columns=["Price"])

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:

        invalid_data.to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

        raw_data.to_excel(
            writer,
            sheet_name="Year 2010-2011",
            index=False,
        )

    with pytest.raises(
        ValueError,
        match="Missing columns",
    ):
        load_dataset()


def test_load_and_combine_worksheets(
    tmp_path: Path,
    raw_data: pd.DataFrame,
    workbook_config: dict[str, Any],
) -> None:
    """Verify that both worksheets are combined."""

    path = tmp_path / "test_retail.xlsx"

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:

        raw_data.iloc[:2].to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

        raw_data.iloc[2:].to_excel(
            writer,
            sheet_name="Year 2010-2011",
            index=False,
        )

    result = load_dataset()

    assert result.shape == (4, 8)

    assert list(result.columns) == list(
        COLUMN_MAPPING.values()
    )


def test_loader_chronological_sorting(
    tmp_path: Path,
    raw_data: pd.DataFrame,
    workbook_config: dict[str, Any],
) -> None:
    """Verify that combined transactions are sorted by date."""

    path = tmp_path / "test_retail.xlsx"

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:

        raw_data.iloc[2:].to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

        raw_data.iloc[:2].to_excel(
            writer,
            sheet_name="Year 2010-2011",
            index=False,
        )

    result = load_dataset()

    assert result["invoice_date"].is_monotonic_increasing


# ============================================================
# Dataset Validation Tests
# ============================================================


def test_valid_dataset(
    valid_data: pd.DataFrame,
) -> None:
    """Accept a valid transaction dataset."""

    assert validate_dataset(valid_data) is None


def test_empty_dataset() -> None:
    """Reject an empty dataset."""

    with pytest.raises(
        ValueError,
        match="Dataset is empty",
    ):
        validate_dataset(pd.DataFrame())


def test_missing_required_column(
    valid_data: pd.DataFrame,
) -> None:
    """Reject missing required columns."""

    invalid_data = valid_data.drop(columns=["price"])

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        validate_dataset(invalid_data)


def test_invalid_string_type(
    valid_data: pd.DataFrame,
) -> None:
    """Reject invalid string column types."""

    valid_data["country"] = [1, 2, 3, 4]

    with pytest.raises(
        ValueError,
        match="must contain strings",
    ):
        validate_dataset(valid_data)


def test_invalid_numeric_type(
    valid_data: pd.DataFrame,
) -> None:
    """Reject invalid numeric column types."""

    valid_data["quantity"] = (
        valid_data["quantity"].astype("string")
    )

    with pytest.raises(
        ValueError,
        match="must be numeric",
    ):
        validate_dataset(valid_data)


def test_invalid_customer_id_type(
    valid_data: pd.DataFrame,
) -> None:
    """Reject noninteger customer identifiers."""

    valid_data["customer_id"] = (
        valid_data["customer_id"].astype("float64")
    )

    with pytest.raises(
        ValueError,
        match="integer data type",
    ):
        validate_dataset(valid_data)


def test_invalid_datetime_type(
    valid_data: pd.DataFrame,
) -> None:
    """Reject non-datetime invoice dates."""

    valid_data["invoice_date"] = (
        valid_data["invoice_date"].astype("string")
    )

    with pytest.raises(
        ValueError,
        match="datetime data type",
    ):
        validate_dataset(valid_data)


def test_missing_transaction_date(
    valid_data: pd.DataFrame,
) -> None:
    """Reject missing transaction dates."""

    valid_data.loc[0, "invoice_date"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Missing transaction dates",
    ):
        validate_dataset(valid_data)


def test_date_before_expected_range(
    valid_data: pd.DataFrame,
) -> None:
    """Reject transactions before the configured date range."""

    valid_data.loc[0, "invoice_date"] = pd.Timestamp(
        "2008-01-01"
    )

    with pytest.raises(
        ValueError,
        match="outside the expected date range",
    ):
        validate_dataset(valid_data)


def test_date_after_expected_range(
    valid_data: pd.DataFrame,
) -> None:
    """Reject transactions after the configured date range."""

    valid_data.loc[3, "invoice_date"] = pd.Timestamp(
        "2012-01-01"
    )

    with pytest.raises(
        ValueError,
        match="outside the expected date range",
    ):
        validate_dataset(valid_data)


def test_date_boundary_acceptance(
    valid_data: pd.DataFrame,
) -> None:
    """Accept transactions on the configured boundary dates."""

    valid_data.loc[0, "invoice_date"] = pd.Timestamp(
        "2009-12-01 00:00:00"
    )

    valid_data.loc[3, "invoice_date"] = pd.Timestamp(
        "2011-12-09 23:59:59"
    )

    assert validate_dataset(valid_data) is None


def test_unsorted_transactions(
    valid_data: pd.DataFrame,
) -> None:
    """Reject transactions that are not chronologically ordered."""

    invalid_data = valid_data.iloc[::-1]

    with pytest.raises(
        ValueError,
        match="not chronologically ordered",
    ):
        validate_dataset(invalid_data)


def test_acceptable_customer_null_rate(
    valid_data: pd.DataFrame,
) -> None:
    """Accept a customer ID null rate at the 25% threshold."""

    valid_data.loc[0, "customer_id"] = pd.NA

    assert validate_dataset(valid_data) is None


def test_excessive_customer_null_rate(
    valid_data: pd.DataFrame,
) -> None:
    """Reject a customer ID null rate above 25%."""

    valid_data.loc[[0, 1], "customer_id"] = pd.NA

    with pytest.raises(
        ValueError,
        match="Null rate for customer_id exceeds threshold",
    ):
        validate_dataset(valid_data)


def test_excessive_description_null_rate(
    valid_data: pd.DataFrame,
) -> None:
    """Reject a description null rate above 1%."""

    valid_data.loc[0, "description"] = pd.NA

    with pytest.raises(
        ValueError,
        match="Null rate for description exceeds threshold",
    ):
        validate_dataset(valid_data)


def test_missing_invoice(
    valid_data: pd.DataFrame,
) -> None:
    """Reject missing invoice identifiers."""

    valid_data.loc[0, "invoice"] = pd.NA

    with pytest.raises(
        ValueError,
        match="Null rate for invoice exceeds threshold",
    ):
        validate_dataset(valid_data)


# ============================================================
# Dataset Inspection Tests
# ============================================================


def test_inspect_dataset(
    valid_data: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify that dataset inspection produces statistics."""

    with caplog.at_level("INFO"):
        inspect_dataset(valid_data)

    assert "Total transactions: 4" in caplog.text
    assert "Total columns: 8" in caplog.text
    assert "Negative quantity records: 1" in caplog.text


def test_inspect_missing_values(
    valid_data: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify that missing values produce warning logs."""

    valid_data.loc[0, "customer_id"] = pd.NA

    with caplog.at_level("WARNING"):
        inspect_dataset(valid_data)

    assert (
        "Missing values detected in customer_id"
        in caplog.text
    )