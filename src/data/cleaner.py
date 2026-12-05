"""Clean and prepare retail transactions for downstream analysis."""

from typing import Any

import pandas as pd

from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate transaction rows."""

    before = len(df)

    result = df.drop_duplicates().copy()

    logger.info(
        "Exact duplicates removed: %d",
        before - len(result),
    )

    return result.reset_index(drop=True)


def recover_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Recover missing descriptions from earlier valid product records."""

    result = df.copy()

    missing_before = int(result["description"].isna().sum())

    valid_mask = (
        result["description"].notna()
        & result["description"].str.strip().ne("")
        & result["transaction_type"].eq("purchase")
    )

    # Use only descriptions observed at an earlier timestamp.
    # This prevents future information from entering past records.

    known = result.loc[
        valid_mask,
        ["stock_code", "invoice_date", "description"],
    ].copy()

    known = known.drop_duplicates(
        subset=["stock_code", "invoice_date"],
        keep="first",
    )

    missing = result.loc[
        result["description"].isna(),
        ["stock_code", "invoice_date"],
    ].copy()

    if not known.empty and not missing.empty:

        missing["_row_index"] = missing.index

        matched = pd.merge_asof(
            missing.sort_values("invoice_date"),
            known.sort_values("invoice_date"),
            on="invoice_date",
            by="stock_code",
            direction="backward",
            allow_exact_matches=False,
        )

        recovered = matched.dropna(
            subset=["description"]
        )

        result.loc[
            recovered["_row_index"].to_numpy(),
            "description",
        ] = recovered["description"].to_numpy()

    missing_after = int(result["description"].isna().sum())

    logger.info(
        "Descriptions recovered: %d",
        missing_before - missing_after,
    )

    logger.info(
        "Unresolved missing descriptions: %d",
        missing_after,
    )

    return result


def classify_transactions(
    df: pd.DataFrame,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Classify transactions without deleting financial information."""

    result = df.copy()

    normalized_codes = (
        result["stock_code"]
        .str.strip()
        .str.upper()
    )

    administrative_codes = {
        str(code).strip().upper()
        for code in settings["administrative_stock_codes"]
    }

    unresolved_codes = {
        str(code).strip().upper()
        for code in settings["unresolved_stock_codes"]
    }

    voucher_prefixes = tuple(
        str(prefix).upper()
        for prefix in settings["voucher_prefixes"]
    )

    cancellation_prefix = str(
        settings["cancellation_prefix"]
    ).upper()

    result["is_administrative"] = normalized_codes.isin(
        administrative_codes
    )

    result["is_voucher"] = normalized_codes.str.startswith(
        voucher_prefixes,
        na=False,
    )

    result["requires_review"] = normalized_codes.isin(
        unresolved_codes
    )

    result["is_cancellation"] = (
        result["invoice"]
        .str.upper()
        .str.startswith(
            cancellation_prefix,
            na=False,
        )
    )

    result["has_customer_id"] = (
        result["customer_id"].notna()
    )

    result["is_valid_price"] = result["price"] > 0

    result["transaction_type"] = pd.Series(
        "unclassified",
        index=result.index,
        dtype="string",
    )

    eligible_product = (
        ~result["is_administrative"]
        & ~result["is_voucher"]
        & ~result["requires_review"]
    )

    purchase_mask = (
        eligible_product
        & result["is_valid_price"]
        & (result["quantity"] > 0)
        & ~result["is_cancellation"]
    )

    return_mask = (
        eligible_product
        & result["is_valid_price"]
        & (result["quantity"] < 0)
        & result["is_cancellation"]
    )

    adjustment_mask = (
        eligible_product
        & (result["quantity"] < 0)
        & ~result["is_cancellation"]
    )

    invalid_price_mask = (
        eligible_product
        & ~result["is_valid_price"]
    )

    zero_quantity_mask = (
        eligible_product
        & (result["quantity"] == 0)
    )

    result.loc[
        purchase_mask,
        "transaction_type",
    ] = "purchase"

    result.loc[
        return_mask,
        "transaction_type",
    ] = "return"

    result.loc[
        adjustment_mask,
        "transaction_type",
    ] = "inventory_adjustment"

    result.loc[
        invalid_price_mask,
        "transaction_type",
    ] = "invalid_price"

    result.loc[
        zero_quantity_mask,
        "transaction_type",
    ] = "zero_quantity"

    result.loc[
        result["is_administrative"],
        "transaction_type",
    ] = "administrative"

    result.loc[
        result["is_voucher"],
        "transaction_type",
    ] = "voucher"

    result.loc[
        result["requires_review"],
        "transaction_type",
    ] = "requires_review"

    # Preserve discount records for future discount analysis.

    result.loc[
        normalized_codes.eq("D"),
        "transaction_type",
    ] = "discount"

    inconsistent_cancellation = (
        eligible_product
        & result["is_cancellation"]
        & (result["quantity"] >= 0)
    )

    result.loc[
        inconsistent_cancellation,
        "transaction_type",
    ] = "requires_review"

    result["requires_review"] = (
        result["requires_review"]
        | result["transaction_type"].isin(
            [
                "requires_review",
                "unclassified",
                "inventory_adjustment",
            ]
        )
    )

    # Preserve signed monetary values.
    # Negative quantities produce negative transaction values.

    result["transaction_value"] = (
        result["quantity"] * result["price"]
    )

    for transaction_type, count in (
        result["transaction_type"].value_counts().items()
    ):
        logger.info(
            "Transaction type=%s | records=%d",
            transaction_type,
            count,
        )

    return result


def flag_outliers(
    df: pd.DataFrame,
    multiplier: float,
) -> pd.DataFrame:
    """Flag IQR outliers without deleting potential wholesale orders."""

    if multiplier <= 0:
        raise ValueError(
            "IQR multiplier must be positive."
        )

    result = df.copy()

    purchase_mask = result["transaction_type"].eq(
        "purchase"
    )

    for column in ["quantity", "price"]:

        flag_column = f"is_{column}_outlier"

        result[flag_column] = False

        values = result.loc[purchase_mask, column]

        if values.empty:
            continue

        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))

        iqr = q3 - q1

        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        outlier_mask = (
            purchase_mask
            & (
                (result[column] < lower)
                | (result[column] > upper)
            )
        )

        result.loc[
            outlier_mask,
            flag_column,
        ] = True

        logger.info(
            "IQR | column=%s | lower=%.4f | "
            "upper=%.4f | outliers=%d",
            column,
            lower,
            upper,
            int(outlier_mask.sum()),
        )

    result["is_statistical_outlier"] = (
        result["is_quantity_outlier"]
        | result["is_price_outlier"]
    )

    return result


def create_analysis_datasets(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create eligible customer-level and product-level datasets."""

    eligible = df["transaction_type"].isin(
        ["purchase", "return"]
    )

    product_transactions = df.loc[
        eligible
    ].copy()

    customer_transactions = df.loc[
        eligible & df["has_customer_id"]
    ].copy()

    logger.info(
        "Product transaction records: %d",
        len(product_transactions),
    )

    logger.info(
        "Customer transaction records: %d",
        len(customer_transactions),
    )

    return (
        customer_transactions.reset_index(drop=True),
        product_transactions.reset_index(drop=True),
    )


def clean_dataset(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, int],
]:
    """Execute reproducible transaction cleaning operations."""

    if df.empty:
        raise ValueError(
            "Cannot clean an empty dataset."
        )

    settings = load_config()["cleaning"]

    logger.info("Starting transaction cleaning")

    raw_count = len(df)

    result = df.copy()

    missing_descriptions_before = int(
        result["description"].isna().sum()
    )

    if settings["remove_exact_duplicates"]:
        result = remove_duplicates(result)

    duplicate_count = raw_count - len(result)

    missing_after_deduplication = int(
        result["description"].isna().sum()
    )

    result = classify_transactions(
        result,
        settings,
    )

    result = recover_descriptions(result)

    result = flag_outliers(
        result,
        float(settings["outlier"]["iqr_multiplier"]),
    )

    result = result.sort_values(
        "invoice_date",
        kind="stable",
    ).reset_index(drop=True)

    customer_data, product_data = (
        create_analysis_datasets(result)
    )

    missing_descriptions_after = int(
        result["description"].isna().sum()
    )

    summary = {
        "raw_records": raw_count,
        "duplicates_removed": duplicate_count,
        "master_records": len(result),
        "customer_records": len(customer_data),
        "product_records": len(product_data),
        "missing_customer_ids": int(
            result["customer_id"].isna().sum()
        ),
        "missing_descriptions_before": (
            missing_descriptions_before
        ),
        "descriptions_recovered": (
            missing_after_deduplication
            - missing_descriptions_after
        ),
        "missing_descriptions_after": (
            missing_descriptions_after
        ),
        "administrative_records": int(
            result["is_administrative"].sum()
        ),
        "voucher_records": int(
            result["is_voucher"].sum()
        ),
        "purchase_records": int(
            result["transaction_type"].eq(
                "purchase"
            ).sum()
        ),
        "return_records": int(
            result["transaction_type"].eq(
                "return"
            ).sum()
        ),
        "inventory_adjustments": int(
            result["transaction_type"].eq(
                "inventory_adjustment"
            ).sum()
        ),
        "discount_records": int(
            result["transaction_type"].eq(
                "discount"
            ).sum()
        ),
        "nonpositive_price_records": int(
            (~result["is_valid_price"]).sum()
        ),
        "requires_review_records": int(
            result["requires_review"].sum()
        ),
        "quantity_outliers": int(
            result["is_quantity_outlier"].sum()
        ),
        "price_outliers": int(
            result["is_price_outlier"].sum()
        ),
        "total_statistical_outliers": int(
            result["is_statistical_outlier"].sum()
        ),
    }

    for metric, value in summary.items():
        logger.info(
            "Cleaning summary | %s=%d",
            metric,
            value,
        )

    logger.info("Transaction cleaning completed")

    return (
        result,
        customer_data,
        product_data,
        summary,
    )


def save_cleaned_datasets(
    master_data: pd.DataFrame,
    customer_data: pd.DataFrame,
    product_data: pd.DataFrame,
    summary: dict[str, int],
) -> None:
    """Save cleaned intermediate datasets and cleaning statistics."""

    config = load_config()

    output_directory = get_project_path(
        config["paths"]["interim_data"]
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_settings = config["cleaning"]["output"]

    datasets = {
        "master_transactions": master_data,
        "customer_transactions": customer_data,
        "product_transactions": product_data,
        "cleaning_summary": pd.DataFrame(
            list(summary.items()),
            columns=["metric", "value"],
        ),
    }

    for name, dataset in datasets.items():

        output_path = (
            output_directory
            / output_settings[name]
        )

        dataset.to_csv(
            output_path,
            index=False,
            encoding="utf-8",
        )

        logger.info(
            "Saved dataset: %s | records=%d",
            output_path,
            len(dataset),
        )