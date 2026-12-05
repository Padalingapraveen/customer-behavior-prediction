"""Load and standardize the Online Retail II transaction dataset."""

import pandas as pd

from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)

COLUMN_MAPPING = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def standardize_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize transaction column names and data types."""

    df = df.rename(columns=COLUMN_MAPPING).copy()

    string_columns = [
        "invoice",
        "stock_code",
        "description",
        "country",
    ]

    for column in string_columns:
        df[column] = df[column].astype("string")

    df["quantity"] = pd.to_numeric(
        df["quantity"], errors="raise"
    )

    df["price"] = pd.to_numeric(
        df["price"], errors="raise"
    )

    df["customer_id"] = pd.to_numeric(
        df["customer_id"], errors="raise"
    ).astype("Int64")

    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"], errors="raise"
    )

    return df


def load_dataset() -> pd.DataFrame:
    """Load both configured worksheets into one transaction table."""

    config = load_config()
    dataset_config = config["dataset"]

    file_path = (
        get_project_path(config["paths"]["raw_data"])
        / dataset_config["filename"]
    )

    if not file_path.is_file():
        logger.error("Dataset not found: %s", file_path)
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    logger.info("Loading dataset: %s", file_path)

    required_columns = dataset_config["required_columns"]
    required_sheets = dataset_config["sheets"]

    frames: list[pd.DataFrame] = []

    with pd.ExcelFile(file_path, engine="openpyxl") as workbook:

        missing_sheets = set(required_sheets) - set(
            workbook.sheet_names
        )

        if missing_sheets:
            raise ValueError(
                f"Missing worksheets: {sorted(missing_sheets)}"
            )

        for sheet in required_sheets:

            logger.info("Loading worksheet: %s", sheet)

            df = pd.read_excel(
                workbook,
                sheet_name=sheet,
                dtype={
                    "Invoice": "string",
                    "StockCode": "string",
                },
            )

            missing_columns = set(required_columns) - set(
                df.columns
            )

            if missing_columns:
                raise ValueError(
                    f"Missing columns in {sheet}: "
                    f"{sorted(missing_columns)}"
                )

            logger.info(
                "Worksheet %s loaded: %d rows, %d columns",
                sheet,
                df.shape[0],
                df.shape[1],
            )

            frames.append(df[required_columns])

    combined = pd.concat(frames, ignore_index=True)

    combined = standardize_data(combined)

    combined = combined.sort_values(
        by="invoice_date",
        kind="stable",
    ).reset_index(drop=True)

    logger.info(
        "Combined dataset loaded: %d rows, %d columns",
        combined.shape[0],
        combined.shape[1],
    )

    return combined