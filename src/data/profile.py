"""Profile raw retail transactions before data cleaning."""

import pandas as pd

from src.data.loader import load_dataset
from src.data.validator import validate_dataset
from src.utils.logger import configure_logging, get_logger


logger = get_logger(__name__)


def profile_stock_codes(df: pd.DataFrame) -> None:
    """Inspect stock codes that do not match common product formats."""

    standard_pattern = r"^\d{5}[A-Za-z]*$"

    unusual_mask = ~df["stock_code"].str.fullmatch(
        standard_pattern,
        na=False,
    )

    unusual = df.loc[unusual_mask]

    summary = (
        unusual.groupby("stock_code")
        .agg(
            records=("invoice", "size"),
            description=("description", "first"),
        )
        .sort_values("records", ascending=False)
    )

    print("\n" + "=" * 70)
    print("NON-STANDARD STOCK CODES")
    print("=" * 70)

    print("Total records:", len(unusual))
    print("Unique codes:", unusual["stock_code"].nunique())

    print(summary.to_string())


def profile_transactions(df: pd.DataFrame) -> None:
    """Inspect cancellations, returns and price adjustments."""

    cancelled = df["invoice"].str.upper().str.startswith(
        "C",
        na=False,
    )

    negative_quantity = df["quantity"] < 0
    negative_price = df["price"] < 0
    zero_price = df["price"] == 0

    print("\n" + "=" * 70)
    print("TRANSACTION CLASSIFICATION")
    print("=" * 70)

    print("Cancellation invoices:", cancelled.sum())

    print(
        "Cancellation with negative quantity:",
        (cancelled & negative_quantity).sum(),
    )

    print(
        "Cancellation with non-negative quantity:",
        (cancelled & ~negative_quantity).sum(),
    )

    print(
        "Negative quantity without cancellation prefix:",
        (~cancelled & negative_quantity).sum(),
    )

    print("Negative prices:", negative_price.sum())
    print("Zero prices:", zero_price.sum())

    print("\nNegative price records:")

    print(
        df.loc[negative_price]
        .head(20)
        .to_string(index=False)
    )

    print("\nMost frequent zero-price stock codes:")

    print(
        df.loc[zero_price, "stock_code"]
        .value_counts()
        .head(20)
        .to_string()
    )


def profile_descriptions(df: pd.DataFrame) -> None:
    """Inspect missing descriptions and possible recovery."""

    missing = df["description"].isna()

    available_codes = df.loc[
        df["description"].notna(),
        "stock_code",
    ].unique()

    recoverable = (
        missing
        & df["stock_code"].isin(available_codes)
    )

    print("\n" + "=" * 70)
    print("MISSING DESCRIPTION ANALYSIS")
    print("=" * 70)

    print("Missing descriptions:", missing.sum())

    print(
        "Potentially recoverable descriptions:",
        recoverable.sum(),
    )

    print(
        "Descriptions without known mapping:",
        (missing & ~recoverable).sum(),
    )


def profile_duplicates(df: pd.DataFrame) -> None:
    """Compare exact duplicates and repeated invoice products."""

    exact_duplicates = df.duplicated()

    repeated_products = df.duplicated(
        subset=["invoice", "stock_code"],
        keep=False,
    )

    print("\n" + "=" * 70)
    print("DUPLICATE ANALYSIS")
    print("=" * 70)

    print(
        "Exact duplicate rows beyond first occurrence:",
        exact_duplicates.sum(),
    )

    print(
        "Rows sharing invoice and stock code:",
        repeated_products.sum(),
    )

    print("\nExample exact duplicate rows:")

    print(
        df.loc[exact_duplicates]
        .head(10)
        .to_string(index=False)
    )


def profile_outliers(df: pd.DataFrame) -> None:
    """Inspect IQR bounds for positive purchase transactions."""

    cancelled = df["invoice"].str.upper().str.startswith(
        "C",
        na=False,
    )

    purchases = df.loc[
        (df["quantity"] > 0)
        & (df["price"] > 0)
        & ~cancelled
    ]

    print("\n" + "=" * 70)
    print("OUTLIER ANALYSIS")
    print("=" * 70)

    print("Positive purchase candidates:", len(purchases))

    for column in ["quantity", "price"]:

        values = purchases[column]

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        print(f"\nColumn: {column}")

        print(
            values.describe(
                percentiles=[
                    0.25,
                    0.50,
                    0.75,
                    0.90,
                    0.95,
                    0.99,
                    0.999,
                ]
            ).to_string()
        )

        print(f"Q1: {q1:.4f}")
        print(f"Q3: {q3:.4f}")
        print(f"IQR: {iqr:.4f}")
        print(f"Lower bound: {lower_bound:.4f}")
        print(f"Upper bound: {upper_bound:.4f}")
        print(f"IQR outliers: {outliers.sum()}")

        print(
            f"Outlier percentage: "
            f"{outliers.mean() * 100:.2f}%"
        )

        print(f"\nTop 10 records by {column}:")

        print(
            purchases.nlargest(10, column)
            .to_string(index=False)
        )


def main() -> None:
    """Execute raw transaction profiling."""

    configure_logging()

    logger.info("Starting pre-cleaning data profiling")

    df = load_dataset()

    validate_dataset(df)

    profile_stock_codes(df)
    profile_transactions(df)
    profile_descriptions(df)
    profile_duplicates(df)
    profile_outliers(df)

    logger.info("Pre-cleaning profiling completed successfully")


if __name__ == "__main__":
    main()