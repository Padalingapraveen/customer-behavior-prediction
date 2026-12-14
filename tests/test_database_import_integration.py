"""PostgreSQL integration tests for historical database import."""

import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal
from threading import Barrier
from typing import Iterator
from uuid import uuid4

import pandas as pd
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.schema import CreateSchema, DropSchema

from api.database import Base, create_database_manager
from api.schema_manager import APPLICATION_TABLES
from src.data import database_import as importer
from src.data.database_import import (
    CUSTOMER_COLUMNS,
    SEGMENT_COLUMNS,
    TRANSACTION_COLUMNS,
    HistoricalImportError,
    PreparedHistoricalData,
    get_database_revenue,
    get_import_table_counts,
    import_historical_data,
    normalize_copy_value,
)

# Reuse the existing historical importer unit-test fixtures.
import test_database_import as historical_fixtures

_shared_master = historical_fixtures.master_transactions
_shared_customer = historical_fixtures.customer_transactions
_shared_features = historical_fixtures.features
_shared_segments = historical_fixtures.segments
_shared_prepared = historical_fixtures.prepared_data



pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_INTEGRATION") != "1",
    reason="PostgreSQL integration tests are disabled",
)


EMPTY_COUNTS = {
    "customers": 0,
    "transactions": 0,
    "segments": 0,
    "predictions": 0,
}

EXPECTED_COUNTS = {
    "customers": 3,
    "transactions": 6,
    "segments": 2,
    "predictions": 0,
}


# ============================================================
# PostgreSQL Fixtures
# ============================================================


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    """Provide the existing configured PostgreSQL engine."""

    database = create_database_manager()

    try:
        url = database.engine.url

        if url.host not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            pytest.fail(
                "Integration tests require local PostgreSQL"
            )

        if url.database != "customer_behavior":
            pytest.fail(
                "Unexpected integration database"
            )

        assert database.check_health()

        yield database.engine

    finally:
        database.dispose()


@pytest.fixture
def isolated_schema(
    engine: Engine,
) -> Iterator[str]:
    """Create an isolated schema and protect public tables."""

    schema = f"test_import_{uuid4().hex}"

    with engine.connect() as connection:
        public_before = get_import_table_counts(
            connection,
            "public",
        )

    initial_connections = engine.pool.checkedout()

    try:
        with engine.begin() as connection:

            connection.execute(
                CreateSchema(schema)
            )

            isolated_connection = (
                connection.execution_options(
                    schema_translate_map={
                        None: schema,
                    }
                )
            )

            Base.metadata.create_all(
                bind=isolated_connection,
                tables=list(APPLICATION_TABLES),
            )

        with engine.connect() as connection:

            assert get_import_table_counts(
                connection,
                schema,
            ) == EMPTY_COUNTS

        yield schema

    finally:

        with engine.begin() as connection:

            connection.execute(
                DropSchema(
                    schema,
                    cascade=True,
                    if_exists=True,
                )
            )

        assert not inspect(engine).has_schema(schema)

        with engine.connect() as connection:

            public_after = get_import_table_counts(
                connection,
                "public",
            )

        assert public_after == public_before

        assert (
            engine.pool.checkedout()
            == initial_connections
        )


def read_counts(
    engine: Engine,
    schema: str,
) -> dict[str, int]:
    """Read application row counts."""

    with engine.connect() as connection:

        return get_import_table_counts(
            connection,
            schema,
        )


def execute_import(
    engine: Engine,
    schema: str,
    data: PreparedHistoricalData,
):
    """Execute the existing historical import service."""

    return import_historical_data(
        engine,
        data,
        schema=schema,
        chunk_size=2,
    )


# ============================================================
# Successful Database Import
# ============================================================


def test_actual_historical_import(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify a complete atomic PostgreSQL import."""

    result = execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    assert result.customers == 3

    assert result.transactions == 6

    assert result.segments == 2

    assert result.anonymous_transactions == 1

    assert result.prediction_requests == 2

    assert result.gross_revenue == 210.0

    assert result.return_value == 20.0

    assert result.net_revenue == 190.0

    assert result.elapsed_seconds > 0

    assert read_counts(
        engine,
        isolated_schema,
    ) == EXPECTED_COUNTS


@pytest.mark.parametrize(
    "chunk_size",
    [1, 2, 5, 100],
)
def test_actual_import_chunk_sizes(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
    chunk_size: int,
) -> None:
    """Verify different COPY chunk boundaries."""

    result = import_historical_data(
        engine,
        prepared_data,
        schema=isolated_schema,
        chunk_size=chunk_size,
    )

    assert result.transactions == 6

    assert read_counts(
        engine,
        isolated_schema,
    ) == EXPECTED_COUNTS


# ============================================================
# Exact Source Reconciliation
# ============================================================


def test_actual_transaction_reconciliation(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Compare every stored transaction field with source data."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "transactions",
        )

        columns = ", ".join(
            TRANSACTION_COLUMNS
        )

        rows = connection.execute(
            text(
                f"SELECT {columns} FROM {table}"
            )
        ).all()

    actual = Counter(
        tuple(row)
        for row in rows
    )

    expected = Counter(
        tuple(
            normalize_copy_value(value, column)
            for column, value in zip(
                TRANSACTION_COLUMNS,
                row,
                strict=True,
            )
        )
        for row in (
            prepared_data.transactions[
                list(TRANSACTION_COLUMNS)
            ].itertuples(
                index=False,
                name=None,
            )
        )
    )

    assert actual == expected


def test_actual_customer_reconciliation(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify every customer identity and country."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "customers",
        )

        rows = connection.execute(
            text(
                f"""
                SELECT customer_id, country
                FROM {table}
                """
            )
        ).all()

    actual = dict(rows)

    expected = dict(
        prepared_data.customers[
            list(CUSTOMER_COLUMNS)
        ].itertuples(
            index=False,
            name=None,
        )
    )

    assert actual == expected

    assert actual[10001] == "United Kingdom"

    assert actual[10002] == "France"

    assert actual[10003] == "Spain"


def test_actual_segment_reconciliation(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify every imported segment assignment."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "segments",
        )

        columns = ", ".join(
            SEGMENT_COLUMNS
        )

        rows = connection.execute(
            text(
                f"SELECT {columns} FROM {table}"
            )
        ).all()

    actual = {
        tuple(row)
        for row in rows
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
        ) in prepared_data.segments[
            list(SEGMENT_COLUMNS)
        ].itertuples(
            index=False,
            name=None,
        )
    }

    assert actual == expected


# ============================================================
# Transaction Field Preservation
# ============================================================


def test_actual_anonymous_transaction(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify nullable customer references."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "transactions",
        )

        row = connection.execute(
            text(
                f"""
                SELECT customer_id, has_customer_id
                FROM {table}
                WHERE invoice = :invoice
                """
            ),
            {"invoice": "0004"},
        ).one()

    assert row.customer_id is None

    assert row.has_customer_id is False


def test_actual_signed_monetary_values(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify signed financial values and cancellation codes."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "transactions",
        )

        row = connection.execute(
            text(
                f"""
                SELECT
                    invoice,
                    stock_code,
                    quantity,
                    price,
                    transaction_value,
                    is_cancellation
                FROM {table}
                WHERE transaction_type = 'return'
                """
            )
        ).one()

    assert row.invoice == "C0003"

    assert row.stock_code == "00123"

    assert row.quantity == -2

    assert row.price == Decimal("10.0")

    assert row.transaction_value == Decimal("-20.0")

    assert row.is_cancellation is True


def test_actual_nullable_description(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify that missing descriptions remain null."""

    transactions = prepared_data.transactions.copy()

    transactions.loc[0, "description"] = None

    data = replace(
        prepared_data,
        transactions=transactions,
    )

    execute_import(
        engine,
        isolated_schema,
        data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "transactions",
        )

        description = connection.execute(
            text(
                f"""
                SELECT description
                FROM {table}
                WHERE invoice = :invoice
                """
            ),
            {"invoice": "0001"},
        ).scalar_one()

    assert description is None


def test_actual_special_text_preservation(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify Unicode and COPY-special characters."""

    transactions = prepared_data.transactions.copy()

    description = 'Café, "gift"\tbox\nSpecial edition\\'

    transactions.loc[0, "description"] = description

    data = replace(
        prepared_data,
        transactions=transactions,
    )

    execute_import(
        engine,
        isolated_schema,
        data,
    )

    with engine.connect() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "transactions",
        )

        actual = connection.execute(
            text(
                f"""
                SELECT description
                FROM {table}
                WHERE invoice = :invoice
                """
            ),
            {"invoice": "0001"},
        ).scalar_one()

    assert actual == description


# ============================================================
# Financial Integrity
# ============================================================


def test_actual_database_revenue(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify complete and pre-cutoff revenue definitions."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    with engine.connect() as connection:

        complete = get_database_revenue(
            connection,
            isolated_schema,
        )

        historical = get_database_revenue(
            connection,
            isolated_schema,
            date(2011, 9, 1),
        )

    assert complete == {
        "gross_revenue": 210.0,
        "return_value": 20.0,
        "net_revenue": 190.0,
    }

    assert historical == {
        "gross_revenue": 140.0,
        "return_value": 20.0,
        "net_revenue": 120.0,
    }


# ============================================================
# Transaction Rollback
# ============================================================


def test_actual_foreign_key_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Reject unknown transaction customers atomically."""

    transactions = prepared_data.transactions.copy()

    transactions.loc[0, "customer_id"] = 99999

    invalid = replace(
        prepared_data,
        transactions=transactions,
    )

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            invalid,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


def test_actual_customer_flag_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Rollback inconsistent identification flags."""

    transactions = prepared_data.transactions.copy()

    transactions.loc[0, "has_customer_id"] = False

    invalid = replace(
        prepared_data,
        transactions=transactions,
    )

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            invalid,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


def test_actual_segment_constraint_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Rollback all records when segment insertion fails."""

    segments = prepared_data.segments.copy()

    segments.loc[0, "cluster_id"] = -1

    invalid = replace(
        prepared_data,
        segments=segments,
    )

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            invalid,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


def test_actual_duplicate_segment_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify the existing segment uniqueness constraint."""

    segments = pd.concat(
        [
            prepared_data.segments,
            prepared_data.segments.iloc[[0]],
        ],
        ignore_index=True,
    )

    invalid = replace(
        prepared_data,
        segments=segments,
    )

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            invalid,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


def test_actual_copy_failure_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rollback previously copied records after COPY failure."""

    original = importer.copy_dataframe

    completed_tables = []

    def failing_copy(
        connection,
        schema,
        table,
        frame,
        columns,
        chunk_size,
    ):

        if table == "segments":
            raise RuntimeError(
                "Simulated segment COPY failure"
            )

        result = original(
            connection,
            schema,
            table,
            frame,
            columns,
            chunk_size,
        )

        completed_tables.append(table)

        return result

    monkeypatch.setattr(
        importer,
        "copy_dataframe",
        failing_copy,
    )

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert completed_tables == [
        "customers",
        "transactions",
    ]

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


def test_actual_revenue_mismatch_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject inconsistent revenue before committing."""

    original = importer.get_database_revenue

    def incorrect_revenue(
        connection,
        schema,
        cutoff=None,
    ):

        result = original(
            connection,
            schema,
            cutoff,
        )

        result["net_revenue"] += 100.0

        return result

    monkeypatch.setattr(
        importer,
        "get_database_revenue",
        incorrect_revenue,
    )

    with pytest.raises(
        HistoricalImportError,
        match="Revenue mismatch",
    ):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


def test_actual_row_count_mismatch_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject incomplete COPY record counts."""

    original = importer.copy_dataframe

    def incorrect_count(
        connection,
        schema,
        table,
        frame,
        columns,
        chunk_size,
    ):

        result = original(
            connection,
            schema,
            table,
            frame,
            columns,
            chunk_size,
        )

        if table == "transactions":
            return result - 1

        return result

    monkeypatch.setattr(
        importer,
        "copy_dataframe",
        incorrect_count,
    )

    with pytest.raises(
        HistoricalImportError,
        match="COPY record count mismatch",
    ):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS


# ============================================================
# Recovery and Duplicate Protection
# ============================================================


def test_actual_recovery_after_rollback(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify successful recovery following a failed import."""

    transactions = prepared_data.transactions.copy()

    transactions.loc[0, "customer_id"] = 99999

    invalid = replace(
        prepared_data,
        transactions=transactions,
    )

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            invalid,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == EMPTY_COUNTS

    result = execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    assert result.transactions == 6

    assert read_counts(
        engine,
        isolated_schema,
    ) == EXPECTED_COUNTS


def test_actual_duplicate_import_rejected(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Prevent repeated population of historical tables."""

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    before = read_counts(
        engine,
        isolated_schema,
    )

    with pytest.raises(
        HistoricalImportError,
        match="requires empty tables",
    ):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == before


def test_actual_existing_customer_protection(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Protect existing database records from import."""

    with engine.begin() as connection:

        table = importer.qualified_table(
            connection,
            isolated_schema,
            "customers",
        )

        connection.execute(
            text(
                f"""
                INSERT INTO {table}
                    (customer_id, country)
                VALUES
                    (:customer_id, :country)
                """
            ),
            {
                "customer_id": 88888,
                "country": "Existing customer country",
            },
        )

    before = read_counts(
        engine,
        isolated_schema,
    )

    with pytest.raises(
        HistoricalImportError,
        match="requires empty tables",
    ):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == before

    with engine.connect() as connection:

        country = connection.execute(
            text(
                f"""
                SELECT country FROM {table}
                WHERE customer_id = :customer_id
                """
            ),
            {"customer_id": 88888},
        ).scalar_one()

    assert country == "Existing customer country"


def test_actual_existing_prediction_protection(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Protect stored prediction records from historical import."""

    with engine.begin() as connection:

        customers = importer.qualified_table(
            connection,
            isolated_schema,
            "customers",
        )

        predictions = importer.qualified_table(
            connection,
            isolated_schema,
            "predictions",
        )

        connection.execute(
            text(
                f"""
                INSERT INTO {customers}
                    (customer_id, country)
                VALUES
                    (88888, 'France')
                """
            )
        )

        connection.execute(
            text(
                f"""
                INSERT INTO {predictions} (
                    customer_id,
                    prediction_date,
                    prediction_horizon_days,
                    churn_probability,
                    churn_threshold,
                    churn_class,
                    predicted_clv,
                    churn_model_name,
                    churn_experiment_id,
                    clv_model_name,
                    clv_experiment_id
                )
                VALUES (
                    88888,
                    '2011-09-01',
                    90,
                    0.8,
                    0.5,
                    1,
                    100.0,
                    'TestChurn',
                    'test-churn',
                    'TestCLV',
                    'test-clv'
                )
                """
            )
        )

    before = read_counts(
        engine,
        isolated_schema,
    )

    assert before["predictions"] == 1

    with pytest.raises(
        HistoricalImportError,
        match="requires empty tables",
    ):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert read_counts(
        engine,
        isolated_schema,
    ) == before


# ============================================================
# Concurrent Import Protection
# ============================================================


def test_actual_concurrent_import_protection(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Allow exactly one concurrent historical population."""

    barrier = Barrier(2)

    def worker() -> str:

        barrier.wait(timeout=10)

        try:

            execute_import(
                engine,
                isolated_schema,
                prepared_data,
            )

            return "committed"

        except HistoricalImportError as exc:

            if "requires empty tables" not in str(exc):
                raise

            return "rejected"

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        first = executor.submit(worker)

        second = executor.submit(worker)

        outcomes = [
            first.result(timeout=60),
            second.result(timeout=60),
        ]

    assert sorted(outcomes) == [
        "committed",
        "rejected",
    ]

    assert read_counts(
        engine,
        isolated_schema,
    ) == EXPECTED_COUNTS


# ============================================================
# Resource and Public Schema Protection
# ============================================================


def test_actual_connection_pool_recovery(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify that all database connections are released."""

    before = engine.pool.checkedout()

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    assert engine.pool.checkedout() == before

    with pytest.raises(HistoricalImportError):

        execute_import(
            engine,
            isolated_schema,
            prepared_data,
        )

    assert engine.pool.checkedout() == before


def test_actual_public_schema_protection(
    engine: Engine,
    isolated_schema: str,
    prepared_data: PreparedHistoricalData,
) -> None:
    """Verify that isolated imports preserve public table counts."""

    public_before = read_counts(
        engine,
        "public",
    )

    execute_import(
        engine,
        isolated_schema,
        prepared_data,
    )

    assert read_counts(
        engine,
        "public",
    ) == public_before

    assert read_counts(
        engine,
        isolated_schema,
    ) == EXPECTED_COUNTS