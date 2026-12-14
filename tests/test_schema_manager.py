
"""Unit tests for application schema management."""

from unittest.mock import MagicMock, patch

import pytest

from api.schema_manager import (
    APPLICATION_TABLES,
    EXPECTED_TABLES,
    get_existing_tables,
    initialize_schema,
    verify_schema,
)


@pytest.fixture
def engine():
    """Provide a simulated SQLAlchemy engine."""
    return MagicMock()


@pytest.fixture
def inspector():
    """Provide a simulated valid database schema."""
    mock = MagicMock()

    mock.get_table_names.return_value = sorted(EXPECTED_TABLES)

    tables = {
        table.name: table
        for table in APPLICATION_TABLES
    }

    mock.get_columns.side_effect = (
        lambda name, **kwargs: [
            {"name": column.name}
            for column in tables[name].columns
        ]
    )

    mock.get_pk_constraint.side_effect = (
        lambda name, **kwargs: {
            "constrained_columns": [
                column.name
                for column in tables[name].primary_key.columns
            ]
        }
    )

    return mock


def test_expected_tables():
    """Verify the four required PRD entities."""
    assert EXPECTED_TABLES == {
        "customers",
        "transactions",
        "predictions",
        "segments",
    }


def test_get_existing_tables(engine, inspector):
    """Verify database table inspection."""
    with patch(
        "api.schema_manager.inspect",
        return_value=inspector,
    ):
        assert get_existing_tables(engine) == EXPECTED_TABLES

    inspector.get_table_names.assert_called_once_with(
        schema="public"
    )


def test_verify_valid_schema(engine, inspector):
    """Accept a complete application schema."""
    with patch(
        "api.schema_manager.inspect",
        return_value=inspector,
    ):
        verify_schema(engine)


def test_missing_table(engine, inspector):
    """Reject a schema missing required tables."""
    inspector.get_table_names.return_value = ["customers"]

    with patch(
        "api.schema_manager.inspect",
        return_value=inspector,
    ):
        with pytest.raises(
            RuntimeError,
            match="Missing application tables",
        ):
            verify_schema(engine)


def test_missing_columns(engine, inspector):
    """Reject incompatible table columns."""
    inspector.get_columns.side_effect = None
    inspector.get_columns.return_value = []

    with patch(
        "api.schema_manager.inspect",
        return_value=inspector,
    ):
        with pytest.raises(
            RuntimeError,
            match="Column mismatch",
        ):
            verify_schema(engine)


def test_unexpected_columns(engine, inspector):
    """Detect unexpected columns in application tables."""
    inspector.get_columns.side_effect = None
    inspector.get_columns.return_value = [
        {"name": "unexpected_column"}
    ]

    with patch(
        "api.schema_manager.inspect",
        return_value=inspector,
    ):
        with pytest.raises(
            RuntimeError,
            match="unexpected_column",
        ):
            verify_schema(engine)


def test_primary_key_mismatch(engine, inspector):
    """Reject incompatible primary key definitions."""
    inspector.get_pk_constraint.side_effect = None

    inspector.get_pk_constraint.return_value = {
        "constrained_columns": ["incorrect_id"]
    }

    with patch(
        "api.schema_manager.inspect",
        return_value=inspector,
    ):
        with pytest.raises(
            RuntimeError,
            match="Primary key mismatch",
        ):
            verify_schema(engine)


def test_initialize_schema(engine):
    """Create tables safely and verify the resulting schema."""
    connection = engine.begin.return_value.__enter__.return_value

    with (
        patch(
            "api.schema_manager.Base.metadata.create_all"
        ) as create_all,
        patch(
            "api.schema_manager.verify_schema"
        ) as verify,
    ):
        initialize_schema(engine)

    create_all.assert_called_once_with(
        bind=connection,
        tables=list(APPLICATION_TABLES),
        checkfirst=True,
    )

    verify.assert_called_once_with(engine)


def test_initialization_failure(engine):
    """Propagate schema creation failures."""
    with (
        patch(
            "api.schema_manager.Base.metadata.create_all",
            side_effect=RuntimeError("Database failure"),
        ),
        patch(
            "api.schema_manager.verify_schema"
        ) as verify,
    ):
        with pytest.raises(
            RuntimeError,
            match="Database failure",
        ):
            initialize_schema(engine)

    verify.assert_not_called()


def test_verification_failure(engine):
    """Propagate schema verification failures."""
    with (
        patch(
            "api.schema_manager.Base.metadata.create_all"
        ),
        patch(
            "api.schema_manager.verify_schema",
            side_effect=RuntimeError("Invalid schema"),
        ),
    ):
        with pytest.raises(
            RuntimeError,
            match="Invalid schema",
        ):
            initialize_schema(engine)
