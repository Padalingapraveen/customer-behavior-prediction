"""Prepare verified historical data for PostgreSQL import."""

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    PredictionRequest,
)
from src.data.interim_loader import (
    REQUIRED_COLUMNS,
    load_interim_dataset,
    validate_interim_dataset,
)
from src.models.dataset import get_predictor_columns
from src.models.preprocessing import attach_customer_country
from src.utils.config import get_project_path, load_config
import math
from decimal import Decimal
from time import perf_counter

import numpy as np
from psycopg import sql
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

logger = logging.getLogger(__name__)

CUSTOMER_COLUMNS = (
    "customer_id",
    "country",
)

SEGMENT_COLUMNS = (
    "customer_id",
    "prediction_date",
    "cluster_id",
    "segment_name",
)

TRANSACTION_COLUMNS = tuple(REQUIRED_COLUMNS)
IMPORT_CHUNK_SIZE = 10000

HISTORICAL_TABLES = (
    "customers",
    "transactions",
    "segments",
)

PROTECTED_TABLES = (
    "customers",
    "transactions",
    "segments",
    "predictions",
)

REVENUE_ABSOLUTE_TOLERANCE = 0.0001

@dataclass(frozen=True)
class PreparedHistoricalData:
    """Represent validated historical import data."""

    customers: pd.DataFrame
    transactions: pd.DataFrame
    segments: pd.DataFrame
    prediction_requests: tuple[PredictionRequest, ...]
    prediction_date: date


def validate_customer_keys(
    frame: pd.DataFrame,
    name: str,
) -> None:
    """Validate unique positive customer identifiers."""

    if frame.empty:
        raise ValueError(f"{name} is empty")

    if "customer_id" not in frame.columns:
        raise ValueError(f"{name} is missing customer_id")

    identifiers = frame["customer_id"]

    if identifiers.isna().any():
        raise ValueError(
            f"{name} contains missing customer identifiers"
        )

    if not pd.api.types.is_integer_dtype(identifiers):
        raise ValueError(
            f"{name} customer identifiers must be integers"
        )

    if identifiers.le(0).any():
        raise ValueError(
            f"{name} contains non-positive customer identifiers"
        )

    if identifiers.duplicated().any():
        raise ValueError(
            f"{name} contains duplicate customer identifiers"
        )


def validate_prediction_date(
    frame: pd.DataFrame,
    cutoff: date,
    name: str,
) -> pd.DataFrame:
    """Validate a single configured prediction cutoff."""

    if "prediction_date" not in frame.columns:
        raise ValueError(
            f"{name} is missing prediction_date"
        )

    result = frame.copy()

    result["prediction_date"] = pd.to_datetime(
        result["prediction_date"],
        errors="raise",
    )

    if not result["prediction_date"].eq(
        pd.Timestamp(cutoff)
    ).all():
        raise ValueError(
            f"{name} prediction date does not match cutoff"
        )

    return result


def prepare_transactions(
    master: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and preserve cleaned transaction records."""

    validate_interim_dataset(
        master,
        "master_transactions",
    )

    if set(master.columns) != set(TRANSACTION_COLUMNS):
        raise ValueError(
            "Unexpected master transaction columns"
        )

    if master.columns.duplicated().any():
        raise ValueError(
            "Duplicate master transaction columns"
        )

    if master.duplicated().any():
        raise ValueError(
            "Master transactions contain duplicate records"
        )

    identified = master.loc[
        master["customer_id"].notna(),
        "customer_id",
    ]

    if not pd.api.types.is_integer_dtype(identified):
        raise ValueError(
            "Transaction customer identifiers must be integers"
        )

    if identified.le(0).any():
        raise ValueError(
            "Transactions contain invalid customer identifiers"
        )

    for column in ("invoice", "stock_code", "country"):

        if master[column].str.strip().eq("").any():
            raise ValueError(
                f"Transactions contain empty {column} values"
            )

    return master.loc[
        :,
        list(TRANSACTION_COLUMNS),
    ].copy()


def prepare_prediction_requests(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
    cutoff: date,
) -> tuple[PredictionRequest, ...]:
    """Prepare leakage-safe requests for existing serving models."""

    validate_customer_keys(
        features,
        "Customer features",
    )

    if features.columns.duplicated().any():
        raise ValueError(
            "Duplicate customer feature columns"
        )

    expected_columns = {
        "customer_id",
        "prediction_date",
        *get_predictor_columns(),
    }

    if set(features.columns) != expected_columns:
        raise ValueError(
            "Unexpected customer feature columns"
        )

    validated = validate_prediction_date(
        features,
        cutoff,
        "Customer features",
    )

    prepared = attach_customer_country(
        validated,
        customer_transactions,
    )

    prepared["prediction_date"] = (
        prepared["prediction_date"]
        .dt.strftime("%Y-%m-%d")
    )

    columns = [
        "customer_id",
        "prediction_date",
        *MODEL_FEATURE_COLUMNS,
    ]

    records = prepared[columns].to_dict("records")

    requests = tuple(
        PredictionRequest.model_validate(record)
        for record in records
    )

    logger.info(
        "Historical prediction requests prepared: %d",
        len(requests),
    )

    return requests


def prepare_customers(
    transactions: pd.DataFrame,
    requests: tuple[PredictionRequest, ...],
) -> pd.DataFrame:
    """Resolve customer identities without future model leakage."""

    identified = transactions.loc[
        transactions["customer_id"].notna()
    ]

    if identified.empty:
        raise ValueError(
            "No identified historical customers"
        )

    latest = (
        identified.sort_values(
            ["invoice_date", "invoice", "country"],
            kind="stable",
        )
        .drop_duplicates(
            subset=["customer_id"],
            keep="last",
        )
        .set_index("customer_id")["country"]
        .copy()
    )

    historical_countries = {
        request.customer_id: request.country
        for request in requests
    }

    if len(historical_countries) != len(requests):
        raise ValueError(
            "Duplicate prediction customer identifiers"
        )

    missing = (
        set(historical_countries)
        - set(latest.index)
    )

    if missing:
        raise ValueError(
            "Prediction customers missing from transactions"
        )

    # Prediction-ready customers must retain the exact
    # historical country expected by the trained models.
    for customer_id, country in historical_countries.items():
        latest.loc[customer_id] = country

    customers = (
        latest.rename("country")
        .reset_index()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )

    validate_customer_keys(
        customers,
        "Historical customers",
    )

    if customers["country"].isna().any():
        raise ValueError(
            "Historical customers contain missing countries"
        )

    if customers["country"].str.strip().eq("").any():
        raise ValueError(
            "Historical customers contain empty countries"
        )

    customers["customer_id"] = (
        customers["customer_id"].astype("int64")
    )

    return customers[list(CUSTOMER_COLUMNS)]


def prepare_segments(
    segments: pd.DataFrame,
    customers: pd.DataFrame,
    requests: tuple[PredictionRequest, ...],
    cutoff: date,
) -> pd.DataFrame:
    """Validate existing customer segmentation assignments."""

    if segments.columns.duplicated().any():
        raise ValueError(
            "Duplicate segment columns"
        )

    if set(segments.columns) != set(SEGMENT_COLUMNS):
        raise ValueError(
            "Unexpected segment columns"
        )

    validate_customer_keys(
        segments,
        "Customer segments",
    )

    result = validate_prediction_date(
        segments,
        cutoff,
        "Customer segments",
    )

    if result["cluster_id"].isna().any():
        raise ValueError(
            "Missing cluster identifiers"
        )

    if not pd.api.types.is_integer_dtype(
        result["cluster_id"]
    ):
        raise ValueError(
            "Cluster identifiers must be integers"
        )

    if result["cluster_id"].lt(0).any():
        raise ValueError(
            "Negative cluster identifiers"
        )

    if result["cluster_id"].gt(2147483647).any():
        raise ValueError(
            "Cluster identifier exceeds database integer range"
        )

    if result["segment_name"].isna().any():
        raise ValueError(
            "Missing segment names"
        )

    if not result["segment_name"].map(
        lambda value: isinstance(value, str)
    ).all():
        raise ValueError(
            "Segment names must be strings"
        )

    if result["segment_name"].str.strip().eq("").any():
        raise ValueError(
            "Empty segment names"
        )

    mapping = (
        result[["cluster_id", "segment_name"]]
        .drop_duplicates()
    )

    if (
        mapping["cluster_id"].duplicated().any()
        or mapping["segment_name"].duplicated().any()
    ):
        raise ValueError(
            "Inconsistent cluster-to-segment mapping"
        )

    segment_ids = set(result["customer_id"])

    customer_ids = set(customers["customer_id"])

    prediction_ids = {
        request.customer_id
        for request in requests
    }

    if segment_ids != prediction_ids:
        raise ValueError(
            "Segment and prediction customer populations differ"
        )

    if not segment_ids.issubset(customer_ids):
        raise ValueError(
            "Segment customers missing from historical identities"
        )

    return (
        result[list(SEGMENT_COLUMNS)]
        .sort_values("customer_id")
        .reset_index(drop=True)
    )


def prepare_historical_data(
    master: pd.DataFrame,
    customer_transactions: pd.DataFrame,
    features: pd.DataFrame,
    segments: pd.DataFrame,
    cutoff: date,
) -> PreparedHistoricalData:
    """Prepare all historical records without database writes."""

    transactions = prepare_transactions(master)

    validate_interim_dataset(
        customer_transactions,
        "customer_transactions",
    )

    requests = prepare_prediction_requests(
        features,
        customer_transactions,
        cutoff,
    )

    customers = prepare_customers(
        transactions,
        requests,
    )

    prepared_segments = prepare_segments(
        segments,
        customers,
        requests,
        cutoff,
    )

    logger.info(
        "Historical data prepared | customers=%d | "
        "transactions=%d | segments=%d | predictions=%d",
        len(customers),
        len(transactions),
        len(prepared_segments),
        len(requests),
    )

    return PreparedHistoricalData(
        customers=customers,
        transactions=transactions,
        segments=prepared_segments,
        prediction_requests=requests,
        prediction_date=cutoff,
    )


def load_historical_data() -> PreparedHistoricalData:
    """Load existing configured datasets for historical import."""

    config = load_config()

    processed: Path = get_project_path(
        config["paths"]["processed_data"]
    )

    feature_path = processed / config["features"]["output"][
        "advanced_customer_features"
    ]

    segment_path = processed / "customer_segments.csv"

    for path in (feature_path, segment_path):

        if not path.is_file():
            raise FileNotFoundError(
                f"Required historical dataset missing: {path}"
            )

    cutoff = date.fromisoformat(
        str(config["features"]["prediction_date"])
    )

    master = load_interim_dataset(
        "master_transactions"
    )

    customer_transactions = load_interim_dataset(
        "customer_transactions"
    )

    features = pd.read_csv(feature_path)

    segments = pd.read_csv(segment_path)

    return prepare_historical_data(
        master,
        customer_transactions,
        features,
        segments,
        cutoff,
    )

class HistoricalImportError(RuntimeError):
    """Represent a historical database import failure."""


@dataclass(frozen=True)
class HistoricalImportResult:
    """Represent a successfully committed historical import."""

    customers: int
    transactions: int
    segments: int
    anonymous_transactions: int
    prediction_requests: int
    gross_revenue: float
    return_value: float
    net_revenue: float
    elapsed_seconds: float


def qualified_table(
    connection: Connection,
    schema: str,
    table: str,
) -> str:
    """Return a safely quoted database table identifier."""

    if table not in PROTECTED_TABLES:
        raise ValueError("Unsupported historical import table")

    if not isinstance(schema, str) or not schema.strip():
        raise ValueError("Invalid database schema")

    preparer = connection.dialect.identifier_preparer

    return (
        f"{preparer.quote_identifier(schema)}."
        f"{preparer.quote_identifier(table)}"
    )


def get_import_table_counts(
    connection: Connection,
    schema: str,
) -> dict[str, int]:
    """Return row counts for all protected application tables."""

    counts = {}

    for table in PROTECTED_TABLES:

        name = qualified_table(
            connection,
            schema,
            table,
        )

        count = connection.execute(
            text(f"SELECT COUNT(*) FROM {name}")
        ).scalar_one()

        counts[table] = int(count)

    return counts


def lock_import_tables(
    connection: Connection,
    schema: str,
) -> None:
    """Prevent concurrent modifications during historical import."""

    tables = ", ".join(
        qualified_table(connection, schema, table)
        for table in PROTECTED_TABLES
    )

    connection.execute(
        text(
            f"LOCK TABLE {tables} "
            "IN SHARE ROW EXCLUSIVE MODE"
        )
    )


def ensure_empty_import_tables(
    connection: Connection,
    schema: str,
) -> None:
    """Reject imports into nonempty application tables."""

    counts = get_import_table_counts(
        connection,
        schema,
    )

    occupied = {
        table: count
        for table, count in counts.items()
        if count != 0
    }

    if occupied:
        raise HistoricalImportError(
            f"Historical import requires empty tables: "
            f"{occupied}"
        )


def normalize_copy_value(
    value: object,
    column: str,
) -> object:
    """Convert DataFrame values to PostgreSQL-compatible scalars."""

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, pd.Timestamp):

        if column == "prediction_date":
            return value.date()

        return value.to_pydatetime()

    if column in {"price", "transaction_value"}:

        amount = Decimal(str(value))

        if not amount.is_finite():
            raise ValueError(
                f"Non-finite monetary value in {column}"
            )

        return amount

    return value


def copy_dataframe(
    connection: Connection,
    schema: str,
    table: str,
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    chunk_size: int = IMPORT_CHUNK_SIZE,
) -> int:
    """Import DataFrame records using PostgreSQL COPY."""

    if table not in HISTORICAL_TABLES:
        raise ValueError("Unsupported COPY destination")

    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError(
            "COPY chunk size must be a positive integer"
        )

    if frame.empty:
        raise ValueError(
            f"Cannot import empty dataset: {table}"
        )

    if frame.columns.duplicated().any():
        raise ValueError(
            f"Duplicate columns in {table}"
        )

    if set(frame.columns) != set(columns):
        raise ValueError(
            f"Unexpected COPY columns for {table}"
        )

    statement = sql.SQL(
        "COPY {} ({}) FROM STDIN"
    ).format(
        sql.Identifier(schema, table),
        sql.SQL(", ").join(
            sql.Identifier(column)
            for column in columns
        ),
    )

    driver_connection = (
        connection.connection.driver_connection
    )

    copied = 0

    with driver_connection.cursor() as cursor:

        with cursor.copy(statement) as copy:

            for start in range(
                0,
                len(frame),
                chunk_size,
            ):

                chunk = frame.iloc[
                    start:start + chunk_size
                ][list(columns)]

                for row in chunk.itertuples(
                    index=False,
                    name=None,
                ):

                    values = tuple(
                        normalize_copy_value(value, column)
                        for column, value in zip(
                            columns,
                            row,
                            strict=True,
                        )
                    )

                    copy.write_row(values)

                    copied += 1

    logger.info(
        "Historical COPY completed | table=%s | rows=%d",
        table,
        copied,
    )

    return copied


def get_database_revenue(
    connection: Connection,
    schema: str,
    cutoff: date | None = None,
) -> dict[str, float]:
    """Calculate database revenue using existing EDA definitions."""

    table = qualified_table(
        connection,
        schema,
        "transactions",
    )

    condition = ""
    parameters = {}

    if cutoff is not None:

        condition = "WHERE invoice_date < :cutoff"
        parameters["cutoff"] = cutoff

    query = text(
        f"""
        SELECT
            COALESCE(
                SUM(transaction_value)
                    FILTER (
                        WHERE transaction_type = 'purchase'
                    ),
                0
            ) AS gross_revenue,

            ABS(
                COALESCE(
                    SUM(transaction_value)
                        FILTER (
                            WHERE transaction_type = 'return'
                        ),
                    0
                )
            ) AS return_value

        FROM {table}
        {condition}
        """
    )

    result = connection.execute(
        query,
        parameters,
    ).mappings().one()

    gross = float(result["gross_revenue"])
    returns = float(result["return_value"])

    return {
        "gross_revenue": gross,
        "return_value": returns,
        "net_revenue": gross - returns,
    }


def calculate_source_revenue(
    frame: pd.DataFrame,
) -> dict[str, float]:
    """Return source revenue using the existing EDA implementation."""

    from src.data.eda import calculate_revenue_summary

    summary = calculate_revenue_summary(frame)

    return {
        name: float(summary[name])
        for name in (
            "gross_revenue",
            "return_value",
            "net_revenue",
        )
    }


def verify_revenue_values(
    actual: dict[str, float],
    expected: dict[str, float],
) -> None:
    """Verify database revenue against source revenue."""

    for name, expected_value in expected.items():

        actual_value = actual[name]

        if not math.isclose(
            actual_value,
            expected_value,
            rel_tol=0.0,
            abs_tol=REVENUE_ABSOLUTE_TOLERANCE,
        ):
            raise HistoricalImportError(
                f"Revenue mismatch for {name}: "
                f"expected={expected_value}, "
                f"actual={actual_value}"
            )


def verify_imported_customers(
    connection: Connection,
    schema: str,
    data: PreparedHistoricalData,
) -> None:
    """Verify imported customer identities and countries."""

    table = qualified_table(
        connection,
        schema,
        "customers",
    )

    rows = connection.execute(
        text(
            f"SELECT customer_id, country FROM {table}"
        )
    ).all()

    actual = {
        int(customer_id): country
        for customer_id, country in rows
    }

    expected = {
        int(customer_id): country
        for customer_id, country in (
            data.customers[list(CUSTOMER_COLUMNS)]
            .itertuples(index=False, name=None)
        )
    }

    if actual != expected:
        raise HistoricalImportError(
            "Imported customer identities do not match source"
        )


def verify_imported_segments(
    connection: Connection,
    schema: str,
    data: PreparedHistoricalData,
) -> None:
    """Verify every imported segmentation assignment."""

    table = qualified_table(
        connection,
        schema,
        "segments",
    )

    rows = connection.execute(
        text(
            f"""
            SELECT
                customer_id,
                prediction_date,
                cluster_id,
                segment_name
            FROM {table}
            """
        )
    ).all()

    actual = {
        (
            int(customer_id),
            prediction_date,
            int(cluster_id),
            segment_name,
        )
        for (
            customer_id,
            prediction_date,
            cluster_id,
            segment_name,
        ) in rows
    }

    expected = {
        (
            int(customer_id),
            pd.Timestamp(prediction_date).date(),
            int(cluster_id),
            segment_name,
        )
        for (
            customer_id,
            prediction_date,
            cluster_id,
            segment_name,
        ) in (
            data.segments[list(SEGMENT_COLUMNS)]
            .itertuples(index=False, name=None)
        )
    }

    if actual != expected:
        raise HistoricalImportError(
            "Imported segment assignments do not match source"
        )


def verify_transaction_integrity(
    connection: Connection,
    schema: str,
    data: PreparedHistoricalData,
) -> int:
    """Verify transaction counts, types and anonymous records."""

    table = qualified_table(
        connection,
        schema,
        "transactions",
    )

    result = connection.execute(
        text(
            f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE customer_id IS NULL
                ) AS anonymous_records,

                COUNT(*) FILTER (
                    WHERE has_customer_id <>
                        (customer_id IS NOT NULL)
                ) AS invalid_customer_flags,

                MIN(invoice_date) AS first_transaction,
                MAX(invoice_date) AS last_transaction

            FROM {table}
            """
        )
    ).mappings().one()

    expected_anonymous = int(
        data.transactions["customer_id"]
        .isna()
        .sum()
    )

    actual_anonymous = int(
        result["anonymous_records"]
    )

    if actual_anonymous != expected_anonymous:
        raise HistoricalImportError(
            "Anonymous transaction count mismatch"
        )

    if result["invalid_customer_flags"] != 0:
        raise HistoricalImportError(
            "Database customer flags are inconsistent"
        )

    if pd.Timestamp(
        result["first_transaction"]
    ) != data.transactions["invoice_date"].min():
        raise HistoricalImportError(
            "First transaction timestamp mismatch"
        )

    if pd.Timestamp(
        result["last_transaction"]
    ) != data.transactions["invoice_date"].max():
        raise HistoricalImportError(
            "Last transaction timestamp mismatch"
        )

    type_rows = connection.execute(
        text(
            f"""
            SELECT transaction_type, COUNT(*)
            FROM {table}
            GROUP BY transaction_type
            """
        )
    ).all()

    actual_types = {
        name: int(count)
        for name, count in type_rows
    }

    expected_types = {
        name: int(count)
        for name, count in (
            data.transactions["transaction_type"]
            .value_counts()
            .items()
        )
    }

    if actual_types != expected_types:
        raise HistoricalImportError(
            "Transaction type distribution mismatch"
        )

    return actual_anonymous


def import_historical_data(
    engine: Engine,
    data: PreparedHistoricalData,
    *,
    schema: str,
    chunk_size: int = IMPORT_CHUNK_SIZE,
) -> HistoricalImportResult:
    """Atomically import verified historical application records."""

    if not isinstance(data, PreparedHistoricalData):
        raise TypeError(
            "Expected PreparedHistoricalData"
        )

    if engine.dialect.name != "postgresql":
        raise ValueError(
            "Historical import requires PostgreSQL"
        )

    if engine.dialect.driver != "psycopg":
        raise ValueError(
            "Historical import requires the Psycopg driver"
        )

    started = perf_counter()

    expected_counts = {
        "customers": len(data.customers),
        "transactions": len(data.transactions),
        "segments": len(data.segments),
        "predictions": 0,
    }

    expected_revenue = calculate_source_revenue(
        data.transactions
    )

    historical = data.transactions.loc[
        data.transactions["invoice_date"]
        < pd.Timestamp(data.prediction_date)
    ]

    expected_historical_revenue = (
        calculate_source_revenue(historical)
    )

    del historical

    try:

        with engine.begin() as connection:

            lock_import_tables(
                connection,
                schema,
            )

            ensure_empty_import_tables(
                connection,
                schema,
            )

            destinations = (
                (
                    "customers",
                    data.customers,
                    CUSTOMER_COLUMNS,
                ),
                (
                    "transactions",
                    data.transactions,
                    TRANSACTION_COLUMNS,
                ),
                (
                    "segments",
                    data.segments,
                    SEGMENT_COLUMNS,
                ),
            )

            for table, frame, columns in destinations:

                copied = copy_dataframe(
                    connection,
                    schema,
                    table,
                    frame,
                    columns,
                    chunk_size,
                )

                if copied != expected_counts[table]:
                    raise HistoricalImportError(
                        f"COPY record count mismatch: {table}"
                    )

            actual_counts = get_import_table_counts(
                connection,
                schema,
            )

            if actual_counts != expected_counts:
                raise HistoricalImportError(
                    f"Database population mismatch: "
                    f"expected={expected_counts}, "
                    f"actual={actual_counts}"
                )

            verify_imported_customers(
                connection,
                schema,
                data,
            )

            verify_imported_segments(
                connection,
                schema,
                data,
            )

            anonymous = verify_transaction_integrity(
                connection,
                schema,
                data,
            )

            actual_revenue = get_database_revenue(
                connection,
                schema,
            )

            verify_revenue_values(
                actual_revenue,
                expected_revenue,
            )

            actual_historical_revenue = (
                get_database_revenue(
                    connection,
                    schema,
                    data.prediction_date,
                )
            )

            verify_revenue_values(
                actual_historical_revenue,
                expected_historical_revenue,
            )

            logger.info(
                "Historical import pre-commit "
                "verification completed"
            )

        # engine.begin() commits only after all checks pass.

    except HistoricalImportError:

        logger.warning(
            "Historical database import rejected or rolled back"
        )

        raise

    except Exception as exc:

        logger.error(
            "Historical database import failed"
        )

        raise HistoricalImportError(
            "Unable to complete historical database import"
        ) from exc

    elapsed = perf_counter() - started

    logger.info(
        "Historical database import committed | "
        "schema=%s | customers=%d | transactions=%d | "
        "segments=%d | duration_seconds=%.3f",
        schema,
        actual_counts["customers"],
        actual_counts["transactions"],
        actual_counts["segments"],
        elapsed,
    )

    return HistoricalImportResult(
        customers=actual_counts["customers"],
        transactions=actual_counts["transactions"],
        segments=actual_counts["segments"],
        anonymous_transactions=anonymous,
        prediction_requests=len(data.prediction_requests),
        gross_revenue=actual_revenue["gross_revenue"],
        return_value=actual_revenue["return_value"],
        net_revenue=actual_revenue["net_revenue"],
        elapsed_seconds=elapsed,
    )
