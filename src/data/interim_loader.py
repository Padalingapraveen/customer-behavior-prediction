"""Load and validate cleaned intermediate transaction datasets."""

from typing import Literal

import numpy as np
import pandas as pd

from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


DatasetName = Literal[
    "master_transactions",
    "customer_transactions",
    "product_transactions",
]


BOOLEAN_COLUMNS = [
    "is_administrative",
    "is_voucher",
    "requires_review",
    "is_cancellation",
    "has_customer_id",
    "is_valid_price",
    "is_quantity_outlier",
    "is_price_outlier",
    "is_statistical_outlier",
]


COLUMN_TYPES = {
    "invoice": "string",
    "stock_code": "string",
    "description": "string",
    "quantity": "int64",
    "price": "float64",
    "customer_id": "Int64",
    "country": "string",
    "transaction_type": "string",
    "transaction_value": "float64",
}


COLUMN_TYPES.update(
    {
        column: "boolean"
        for column in BOOLEAN_COLUMNS
    }
)


REQUIRED_COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
    "is_administrative",
    "is_voucher",
    "requires_review",
    "is_cancellation",
    "has_customer_id",
    "is_valid_price",
    "transaction_type",
    "transaction_value",
    "is_quantity_outlier",
    "is_price_outlier",
    "is_statistical_outlier",
]


ALLOWED_DATASETS = {
    "master_transactions",
    "customer_transactions",
    "product_transactions",
}


def validate_interim_dataset(
    df: pd.DataFrame,
    dataset_name: DatasetName,
) -> None:
    """Validate the integrity of a cleaned transaction dataset."""

    if dataset_name not in ALLOWED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    if df.empty:
        raise ValueError(
            f"Dataset is empty: {dataset_name}"
        )

    missing_columns = (
        set(REQUIRED_COLUMNS) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    required_non_null = [
        column
        for column in REQUIRED_COLUMNS
        if column not in ["description", "customer_id"]
    ]

    for column in required_non_null:

        if df[column].isna().any():
            raise ValueError(
                f"Missing values detected in {column}"
            )

    if not pd.api.types.is_datetime64_any_dtype(
        df["invoice_date"]
    ):
        raise ValueError(
            "invoice_date must contain datetime values."
        )

    if not df["invoice_date"].is_monotonic_increasing:
        raise ValueError(
            "Transactions are not chronologically ordered."
        )

    numeric_columns = [
        "quantity",
        "price",
        "transaction_value",
    ]

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite numeric values detected."
        )

    expected_values = (
        df["quantity"] * df["price"]
    )

    if not np.allclose(
        df["transaction_value"],
        expected_values,
        rtol=1e-9,
        atol=1e-8,
    ):
        raise ValueError(
            "Incorrect transaction monetary values."
        )

    if not df["has_customer_id"].eq(
        df["customer_id"].notna()
    ).all():
        raise ValueError(
            "Customer identification flags are inconsistent."
        )

    if dataset_name == "customer_transactions":

        if df["customer_id"].isna().any():
            raise ValueError(
                "Customer dataset contains missing customer IDs."
            )

    if dataset_name in {
        "customer_transactions",
        "product_transactions",
    }:

        valid_types = df["transaction_type"].isin(
            ["purchase", "return"]
        )

        if not valid_types.all():
            raise ValueError(
                "Invalid transaction types in analysis dataset."
            )

        if not df["price"].gt(0).all():
            raise ValueError(
                "Non-positive prices in analysis dataset."
            )

        if df[
            [
                "is_administrative",
                "is_voucher",
                "requires_review",
            ]
        ].any().any():
            raise ValueError(
                "Ineligible records in analysis dataset."
            )

        purchases = df["transaction_type"].eq(
            "purchase"
        )

        returns = df["transaction_type"].eq(
            "return"
        )

        if not df.loc[purchases, "quantity"].gt(0).all():
            raise ValueError(
                "Purchase quantities must be positive."
            )

        if not df.loc[returns, "quantity"].lt(0).all():
            raise ValueError(
                "Return quantities must be negative."
            )

    logger.info(
        "Intermediate dataset validation passed: %s",
        dataset_name,
    )


def load_interim_dataset(
    dataset_name: DatasetName,
) -> pd.DataFrame:
    """Load a configured cleaned CSV with explicit data types."""

    if dataset_name not in ALLOWED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    config = load_config()

    filename = config["cleaning"]["output"][
        dataset_name
    ]

    file_path = (
        get_project_path(
            config["paths"]["interim_data"]
        )
        / filename
    )

    if not file_path.is_file():

        logger.error(
            "Intermediate dataset not found: %s",
            file_path,
        )

        raise FileNotFoundError(
            f"Intermediate dataset not found: {file_path}"
        )

    logger.info(
        "Loading intermediate dataset: %s",
        file_path,
    )

    df = pd.read_csv(
        file_path,
        dtype=COLUMN_TYPES,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )

    if "invoice_date" not in df.columns:
        raise ValueError(
            "Missing required column: invoice_date"
        )

    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"],
        errors="raise",
    )

    validate_interim_dataset(
        df,
        dataset_name,
    )

    logger.info(
        "Dataset loaded | name=%s | rows=%d | columns=%d",
        dataset_name,
        len(df),
        len(df.columns),
    )

    return df