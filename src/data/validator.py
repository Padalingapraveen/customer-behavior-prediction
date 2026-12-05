"""Schema and integrity validation for retail transactions."""

import pandas as pd
from pandas.api.types import (
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

from src.data.loader import COLUMN_MAPPING
from src.utils.config import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate transaction schema, types, dates and missing values."""

    logger.info("Starting dataset validation")

    if df.empty:
        raise ValueError("Dataset is empty.")

    config = load_config()
    validation_config = config["validation"]

    required_columns = [
        COLUMN_MAPPING[column]
        for column in config["dataset"]["required_columns"]
    ]

    # 1. Validate required columns
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # 2. Validate string columns
    string_columns = [
        "invoice",
        "stock_code",
        "description",
        "country",
    ]

    for column in string_columns:
        if not is_string_dtype(df[column]):
            raise ValueError(
                f"Column {column} must contain strings."
            )

    # 3. Validate numeric columns
    for column in ["quantity", "price", "customer_id"]:
        if not is_numeric_dtype(df[column]):
            raise ValueError(
                f"Column {column} must be numeric."
            )

    if not is_integer_dtype(df["customer_id"]):
        raise ValueError(
            "customer_id must have an integer data type."
        )

    # 4. Validate datetime column
    if not is_datetime64_any_dtype(df["invoice_date"]):
        raise ValueError(
            "invoice_date must have a datetime data type."
        )

    if df["invoice_date"].isna().any():
        raise ValueError(
            "Missing transaction dates detected."
        )

    # 5. Read configured date boundaries
    start_date = pd.Timestamp(
        validation_config["expected_start_date"]
    )

    end_date = pd.Timestamp(
        validation_config["expected_end_date"]
    ) + pd.Timedelta(days=1)

    if (
        pd.isna(start_date)
        or pd.isna(end_date)
        or start_date >= end_date
    ):
        raise ValueError(
            "Invalid configured date boundaries."
        )

    invalid_dates = (
        (df["invoice_date"] < start_date)
        | (df["invoice_date"] >= end_date)
    )

    if invalid_dates.any():
        raise ValueError(
            f"Found {int(invalid_dates.sum())} "
            "transactions outside the expected date range."
        )

    # 6. Validate chronological ordering
    if not df["invoice_date"].is_monotonic_increasing:
        raise ValueError(
            "Transactions are not chronologically ordered."
        )

    # 7. Validate configured null-rate thresholds
    max_null_rates = validation_config["max_null_rates"]

    for column in required_columns:

        if column not in max_null_rates:
            raise ValueError(
                f"Missing null-rate threshold for {column}."
            )

        threshold = float(max_null_rates[column])

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"Invalid null-rate threshold for {column}."
            )

        actual_rate = float(df[column].isna().mean())

        logger.info(
            "Null-rate validation | column=%s | "
            "actual=%.2f%% | maximum=%.2f%%",
            column,
            actual_rate * 100,
            threshold * 100,
        )

        if actual_rate > threshold:
            raise ValueError(
                f"Null rate for {column} exceeds threshold: "
                f"{actual_rate:.2%} > {threshold:.2%}"
            )

    logger.info("Dataset validation passed successfully")


def inspect_dataset(df: pd.DataFrame) -> None:
    """Log dataset dimensions, types and initial quality statistics."""

    logger.info("Total transactions: %d", len(df))
    logger.info("Total columns: %d", len(df.columns))

    logger.info(
        "Date range: %s to %s",
        df["invoice_date"].min(),
        df["invoice_date"].max(),
    )

    logger.info(
        "Unique identified customers: %d",
        df["customer_id"].nunique(),
    )

    logger.info(
        "Unique invoices: %d",
        df["invoice"].nunique(),
    )

    logger.info(
        "Unique products: %d",
        df["stock_code"].nunique(),
    )

    logger.info(
        "Unique countries: %d",
        df["country"].nunique(),
    )

    for column in df.columns:

        missing_count = int(df[column].isna().sum())
        missing_rate = df[column].isna().mean() * 100

        logger.info(
            "Column=%s | dtype=%s | missing=%d | missing_rate=%.2f%%",
            column,
            df[column].dtype,
            missing_count,
            missing_rate,
        )

        if missing_count > 0:
            logger.warning(
                "Missing values detected in %s",
                column,
            )

    logger.info(
        "Exact duplicate rows: %d",
        df.duplicated().sum(),
    )

    logger.info(
        "Negative quantity records: %d",
        (df["quantity"] < 0).sum(),
    )

    logger.info(
        "Zero quantity records: %d",
        (df["quantity"] == 0).sum(),
    )

    logger.info(
        "Zero or negative price records: %d",
        (df["price"] <= 0).sum(),
    )