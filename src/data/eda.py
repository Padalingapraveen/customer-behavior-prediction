"""Reusable exploratory analysis for retail customer transactions."""

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
)

from src.data.interim_loader import load_interim_dataset
from src.utils.config import load_config
from src.utils.logger import configure_logging, get_logger


logger = get_logger(__name__)


# ============================================================
# Dataset Overview
# ============================================================


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize dataset columns, types and missing values."""

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    result = pd.DataFrame(
        {
            "column": df.columns,
            "data_type": df.dtypes.astype(str).to_numpy(),
            "missing_count": df.isna().sum().to_numpy(),
            "missing_percentage": (
                df.isna().mean().to_numpy() * 100
            ),
            "unique_values": df.nunique().to_numpy(),
        }
    )

    logger.info(
        "Dataset overview generated | rows=%d | columns=%d",
        len(df),
        len(df.columns),
    )

    return result


# ============================================================
# Univariate Analysis
# ============================================================


def univariate_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate descriptive statistics for numerical variables."""

    columns = [
        "quantity",
        "price",
        "transaction_value",
    ]

    result = df[columns].describe(
        percentiles=[
            0.01,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99,
        ]
    ).T

    result["variance"] = df[columns].var()
    result["skewness"] = df[columns].skew()
    result["kurtosis"] = df[columns].kurt()

    logger.info("Univariate analysis completed")

    return result


# ============================================================
# Revenue Analysis
# ============================================================


def calculate_revenue_summary(
    df: pd.DataFrame,
) -> dict[str, float | int]:
    """Calculate merchandise sales, returns and net revenue."""

    purchases = df.loc[
        df["transaction_type"].eq("purchase")
    ]

    returns = df.loc[
        df["transaction_type"].eq("return")
    ]

    gross_revenue = float(
        purchases["transaction_value"].sum()
    )

    return_value = abs(
        float(returns["transaction_value"].sum())
    )

    total_orders = int(
        purchases["invoice"].nunique()
    )

    purchased_units = int(
        purchases["quantity"].sum()
    )

    returned_units = abs(
        int(returns["quantity"].sum())
    )

    result = {
        "gross_revenue": gross_revenue,
        "return_value": return_value,
        "net_revenue": gross_revenue - return_value,
        "total_orders": total_orders,
        "purchased_units": purchased_units,
        "returned_units": returned_units,
        "average_order_value": (
            gross_revenue / total_orders
            if total_orders > 0
            else 0.0
        ),
        "unit_return_rate": (
            returned_units / purchased_units
            if purchased_units > 0
            else 0.0
        ),
        "identified_customers": int(
            purchases["customer_id"].nunique()
        ),
    }

    logger.info("Revenue summary calculated")

    return result


# ============================================================
# Customer Behavior Analysis
# ============================================================


def customer_behavior_analysis(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize observed customer purchasing and return behavior."""

    identified = df.loc[
        df["customer_id"].notna()
    ].copy()

    purchases = identified.loc[
        identified["transaction_type"].eq("purchase")
    ]

    returns = identified.loc[
        identified["transaction_type"].eq("return")
    ]

    customer_summary = (
        purchases.groupby("customer_id")
        .agg(
            purchase_frequency=("invoice", "nunique"),
            gross_spending=("transaction_value", "sum"),
            total_units=("quantity", "sum"),
            unique_products=("stock_code", "nunique"),
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
        )
    )

    return_summary = (
        returns.groupby("customer_id")
        .agg(
            return_value=("transaction_value", "sum"),
            returned_units=("quantity", "sum"),
        )
        .abs()
    )

    customer_summary = customer_summary.join(
        return_summary,
        how="left",
    )

    return_columns = [
        "return_value",
        "returned_units",
    ]

    customer_summary[return_columns] = (
        customer_summary[return_columns].fillna(0)
    )

    customer_summary["net_spending"] = (
        customer_summary["gross_spending"]
        - customer_summary["return_value"]
    )

    customer_summary["average_order_value"] = (
        customer_summary["gross_spending"]
        / customer_summary["purchase_frequency"]
    )

    customer_summary["average_basket_size"] = (
        customer_summary["total_units"]
        / customer_summary["purchase_frequency"]
    )

    customer_summary["return_rate"] = (
        customer_summary["returned_units"]
        / customer_summary["total_units"]
    )

    customer_summary["observed_lifetime_days"] = (
        customer_summary["last_purchase"]
        - customer_summary["first_purchase"]
    ).dt.days

    customer_summary["is_repeat_customer"] = (
        customer_summary["purchase_frequency"] > 1
    )

    result = customer_summary.reset_index()

    logger.info(
        "Customer behavior analysis completed | customers=%d",
        len(result),
    )

    return result


# ============================================================
# Monthly Revenue and Purchase Trends
# ============================================================


def monthly_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly sales, returns and purchasing activity."""

    data = df.copy()

    data["month"] = (
        data["invoice_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    purchases = data.loc[
        data["transaction_type"].eq("purchase")
    ]

    returns = data.loc[
        data["transaction_type"].eq("return")
    ]

    monthly_sales = (
        purchases.groupby("month")
        .agg(
            gross_revenue=("transaction_value", "sum"),
            orders=("invoice", "nunique"),
            purchased_units=("quantity", "sum"),
            active_customers=("customer_id", "nunique"),
        )
    )

    monthly_returns = (
        returns.groupby("month")
        .agg(
            return_value=("transaction_value", "sum"),
            returned_units=("quantity", "sum"),
        )
        .abs()
    )

    result = monthly_sales.join(
        monthly_returns,
        how="outer",
    ).fillna(0)

    result["net_revenue"] = (
        result["gross_revenue"]
        - result["return_value"]
    )

    result["average_order_value"] = (
        result["gross_revenue"]
        / result["orders"].replace(0, np.nan)
    ).fillna(0)

    result = result.sort_index().reset_index()

    logger.info(
        "Monthly analysis completed | months=%d",
        len(result),
    )

    return result


# ============================================================
# Geographic Analysis
# ============================================================


def country_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compare merchandise purchasing activity across countries."""

    purchases = df.loc[
        df["transaction_type"].eq("purchase")
    ]

    returns = df.loc[
        df["transaction_type"].eq("return")
    ]

    country_sales = (
        purchases.groupby("country")
        .agg(
            gross_revenue=("transaction_value", "sum"),
            orders=("invoice", "nunique"),
            customers=("customer_id", "nunique"),
            purchased_units=("quantity", "sum"),
        )
    )

    country_returns = (
        returns.groupby("country")
        .agg(
            return_value=("transaction_value", "sum"),
            returned_units=("quantity", "sum"),
        )
        .abs()
    )

    result = country_sales.join(
        country_returns,
        how="outer",
    ).fillna(0)

    result["net_revenue"] = (
        result["gross_revenue"]
        - result["return_value"]
    )

    result["average_order_value"] = (
        result["gross_revenue"]
        / result["orders"].replace(0, np.nan)
    ).fillna(0)

    total_revenue = result["gross_revenue"].sum()

    result["revenue_share_percentage"] = (
        result["gross_revenue"] / total_revenue * 100
        if total_revenue > 0
        else 0.0
    )

    result = result.sort_values(
        "gross_revenue",
        ascending=False,
    ).reset_index()

    logger.info(
        "Country analysis completed | countries=%d",
        len(result),
    )

    return result


# ============================================================
# Product Analysis
# ============================================================


def product_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate product sales and return statistics."""

    purchases = df.loc[
        df["transaction_type"].eq("purchase")
    ]

    returns = df.loc[
        df["transaction_type"].eq("return")
    ]

    product_sales = (
        purchases.groupby("stock_code")
        .agg(
            description=("description", "last"),
            gross_revenue=("transaction_value", "sum"),
            purchased_units=("quantity", "sum"),
            orders=("invoice", "nunique"),
            customers=("customer_id", "nunique"),
        )
    )

    product_returns = (
        returns.groupby("stock_code")
        .agg(
            return_value=("transaction_value", "sum"),
            returned_units=("quantity", "sum"),
        )
        .abs()
    )

    result = product_sales.join(
        product_returns,
        how="outer",
    )

    numeric_columns = [
        "gross_revenue",
        "purchased_units",
        "orders",
        "customers",
        "return_value",
        "returned_units",
    ]

    result[numeric_columns] = (
        result[numeric_columns].fillna(0)
    )

    result["net_revenue"] = (
        result["gross_revenue"]
        - result["return_value"]
    )

    result["return_rate"] = (
        result["returned_units"]
        / result["purchased_units"].replace(0, np.nan)
    )

    result = result.sort_values(
        "gross_revenue",
        ascending=False,
    ).reset_index()

    logger.info(
        "Product analysis completed | products=%d",
        len(result),
    )

    return result


# ============================================================
# Seasonality Analysis
# ============================================================


def seasonal_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compare calendar months using complete observed months only."""

    monthly = monthly_analysis(df)

    first_month = (
        df["invoice_date"].min().to_period("M")
    )

    last_month = (
        df["invoice_date"].max().to_period("M")
    )

    # Conservatively exclude boundary months because their
    # full observation coverage cannot be guaranteed.

    periods = monthly["month"].dt.to_period("M")

    complete_months = monthly.loc[
        (periods > first_month)
        & (periods < last_month)
    ].copy()

    complete_months["calendar_month"] = (
        complete_months["month"].dt.month
    )

    result = (
        complete_months.groupby("calendar_month")
        .agg(
            average_gross_revenue=("gross_revenue", "mean"),
            average_net_revenue=("net_revenue", "mean"),
            average_orders=("orders", "mean"),
            average_active_customers=("active_customers", "mean"),
            observed_months=("month", "size"),
        )
        .reset_index()
    )

    logger.info("Seasonality analysis completed")

    return result


# ============================================================
# Correlation Analysis
# ============================================================


def correlation_analysis(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "pearson",
) -> pd.DataFrame:
    """Calculate Pearson or Spearman numerical correlations."""

    if method not in {"pearson", "spearman"}:
        raise ValueError(
            "Correlation method must be pearson or spearman."
        )

    result = df[columns].corr(
        method=method,
    )

    logger.info(
        "Correlation analysis completed | method=%s",
        method,
    )

    return result


# ============================================================
# Variance Inflation Factor
# ============================================================


def calculate_vif(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Measure multicollinearity among numerical variables."""

    if len(columns) < 2:
        raise ValueError(
            "VIF requires at least two variables."
        )

    data = (
        df[columns]
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if len(data) <= len(columns):
        raise ValueError(
            "Insufficient observations for VIF analysis."
        )

    constant_columns = [
        column
        for column in columns
        if data[column].nunique() <= 1
    ]

    if constant_columns:
        raise ValueError(
            f"Constant VIF variables: {constant_columns}"
        )

    # Standardization centers the variables and avoids
    # scale-related numerical instability.

    standardized = (
        data - data.mean()
    ) / data.std(ddof=0)

    values = standardized.to_numpy()

    settings = load_config()["eda"]["vif"]

    warning_threshold = float(
        settings["warning_threshold"]
    )

    high_threshold = float(
        settings["high_threshold"]
    )

    records: list[dict[str, str | float]] = []

    for index, column in enumerate(columns):

        with np.errstate(
            divide="ignore",
            invalid="ignore",
        ):
            vif = float(
                variance_inflation_factor(
                    values,
                    index,
                )
            )

        if vif >= high_threshold:
            interpretation = "High multicollinearity"

        elif vif >= warning_threshold:
            interpretation = "Moderate multicollinearity"

        else:
            interpretation = "Low multicollinearity"

        records.append(
            {
                "variable": column,
                "vif": vif,
                "interpretation": interpretation,
            }
        )

    result = pd.DataFrame(records).sort_values(
        "vif",
        ascending=False,
    ).reset_index(drop=True)

    logger.info("VIF analysis completed")

    return result


# ============================================================
# Complete EDA Workflow
# ============================================================


def run_eda() -> None:
    """Execute the reproducible exploratory analysis workflow."""

    configure_logging()

    logger.info("Starting exploratory data analysis")

    try:

        product_data = load_interim_dataset(
            "product_transactions"
        )

        customer_data = load_interim_dataset(
            "customer_transactions"
        )

        overview = dataset_overview(product_data)

        purchases = product_data.loc[
            product_data["transaction_type"].eq("purchase")
        ]

        statistics = univariate_analysis(purchases)

        revenue = calculate_revenue_summary(
            product_data
        )

        customers = customer_behavior_analysis(
            customer_data
        )

        monthly = monthly_analysis(product_data)

        countries = country_analysis(product_data)

        products = product_analysis(product_data)

        seasonal = seasonal_analysis(product_data)

        correlation_columns = [
            "purchase_frequency",
            "gross_spending",
            "total_units",
            "unique_products",
            "average_order_value",
            "average_basket_size",
        ]

        pearson = correlation_analysis(
            customers,
            correlation_columns,
            method="pearson",
        )

        spearman = correlation_analysis(
            customers,
            correlation_columns,
            method="spearman",
        )

        vif = calculate_vif(
            customers,
            correlation_columns,
        )

        logger.info(
            "Dataset overview:\n%s",
            overview.to_string(index=False),
        )

        logger.info(
            "Numerical statistics:\n%s",
            statistics.round(4).to_string(),
        )

        for metric, value in revenue.items():
            logger.info(
                "Revenue summary | %s=%s",
                metric,
                value,
            )

        logger.info(
            "Customer statistics:\n%s",
            customers[
                correlation_columns
            ].describe().round(4).to_string(),
        )

        logger.info(
            "Repeat customer percentage: %.2f%%",
            customers["is_repeat_customer"].mean() * 100,
        )

        logger.info(
            "Monthly analysis:\n%s",
            monthly.round(4).to_string(index=False),
        )

        settings = load_config()["eda"]

        logger.info(
            "Top countries:\n%s",
            countries.head(
                settings["top_n_countries"]
            ).round(4).to_string(index=False),
        )

        logger.info(
            "Top products:\n%s",
            products.head(
                settings["top_n_products"]
            ).round(4).to_string(index=False),
        )

        logger.info(
            "Seasonality analysis:\n%s",
            seasonal.round(4).to_string(index=False),
        )

        logger.info(
            "Pearson correlation:\n%s",
            pearson.round(4).to_string(),
        )

        logger.info(
            "Spearman correlation:\n%s",
            spearman.round(4).to_string(),
        )

        logger.info(
            "VIF analysis:\n%s",
            vif.round(4).to_string(index=False),
        )

        logger.info(
            "Exploratory data analysis completed successfully"
        )

    except Exception:

        logger.exception(
            "Exploratory data analysis failed"
        )

        raise


if __name__ == "__main__":
    run_eda()