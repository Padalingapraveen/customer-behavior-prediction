"""Integration tests against the local PostgreSQL database."""

import os
from typing import Iterator
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from api.database import (
    DatabaseManager,
    create_database_manager,
)
from api.settings import load_backend_settings


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_INTEGRATION") != "1",
    reason="Explicit PostgreSQL integration opt-in required",
)


@pytest.fixture
def database() -> Iterator[DatabaseManager]:
    """Provide a real PostgreSQL database manager."""

    settings = load_backend_settings()

    assert settings.credentials.host in {
        "127.0.0.1",
        "localhost",
    }

    assert (
        settings.credentials.database
        == "customer_behavior"
    )

    manager = create_database_manager(settings)

    try:
        assert manager.check_health()

        yield manager

    finally:
        manager.dispose()


@pytest.fixture
def test_table(
    database: DatabaseManager,
) -> Iterator[str]:
    """Create and remove an isolated integration test table."""

    table = f"test_db_{uuid4().hex}"

    with database.transaction() as session:
        session.execute(
            text(
                f"""
                CREATE TABLE {table} (
                    id INTEGER PRIMARY KEY,
                    value VARCHAR(100) NOT NULL
                )
                """
            )
        )

    try:
        yield table

    finally:
        with database.transaction() as session:
            session.execute(
                text(f"DROP TABLE IF EXISTS {table}")
            )


def test_actual_database_health(database):
    assert database.check_health() is True


def test_actual_postgresql_driver(database):
    assert database.engine.dialect.name == "postgresql"
    assert database.engine.dialect.driver == "psycopg"


def test_actual_database_identity(database):
    with database.session() as session:
        name = session.execute(
            text("SELECT current_database()")
        ).scalar_one()

        assert name == "customer_behavior"


def test_actual_connection_pool(database):
    pool = database.engine.pool

    assert pool.size() == 5
    assert pool.timeout() == 10


def test_actual_session_query(database):
    with database.session() as session:
        result = session.execute(
            text("SELECT 1")
        ).scalar_one()

        assert result == 1


def test_actual_transaction_commit(database, test_table):
    with database.transaction() as session:
        session.execute(
            text(
                f"""
                INSERT INTO {test_table} (id, value)
                VALUES (:id, :value)
                """
            ),
            {
                "id": 1,
                "value": "committed",
            },
        )

    with database.session() as session:
        value = session.execute(
            text(
                f"SELECT value FROM {test_table} WHERE id = :id"
            ),
            {"id": 1},
        ).scalar_one()

        assert value == "committed"


def test_actual_transaction_rollback(database, test_table):
    with pytest.raises(RuntimeError, match="rollback test"):
        with database.transaction() as session:
            session.execute(
                text(
                    f"""
                    INSERT INTO {test_table} (id, value)
                    VALUES (:id, :value)
                    """
                ),
                {
                    "id": 1,
                    "value": "not committed",
                },
            )

            raise RuntimeError("rollback test")

    with database.session() as session:
        count = session.execute(
            text(f"SELECT COUNT(*) FROM {test_table}")
        ).scalar_one()

        assert count == 0


def test_actual_integrity_error_rollback(
    database,
    test_table,
):
    query = text(
        f"""
        INSERT INTO {test_table} (id, value)
        VALUES (:id, :value)
        """
    )

    with pytest.raises(IntegrityError):
        with database.transaction() as session:
            session.execute(
                query,
                {"id": 1, "value": "first"},
            )

            session.execute(
                query,
                {"id": 1, "value": "duplicate"},
            )

    with database.session() as session:
        count = session.execute(
            text(f"SELECT COUNT(*) FROM {test_table}")
        ).scalar_one()

        assert count == 0


def test_actual_session_without_commit(
    database,
    test_table,
):
    with database.session() as session:
        session.execute(
            text(
                f"""
                INSERT INTO {test_table} (id, value)
                VALUES (:id, :value)
                """
            ),
            {"id": 1, "value": "uncommitted"},
        )

    with database.session() as session:
        count = session.execute(
            text(f"SELECT COUNT(*) FROM {test_table}")
        ).scalar_one()

        assert count == 0


def test_actual_session_independence(database):
    with database.session() as first:
        with database.session() as second:
            assert first is not second

            first_pid = first.execute(
                text("SELECT pg_backend_pid()")
            ).scalar_one()

            second_pid = second.execute(
                text("SELECT pg_backend_pid()")
            ).scalar_one()

            assert first_pid != second_pid


def test_actual_connection_returned_to_pool(database):
    pool = database.engine.pool

    initial = pool.checkedout()

    with database.session() as session:
        session.execute(text("SELECT 1"))

        assert pool.checkedout() == initial + 1

    assert pool.checkedout() == initial


def test_actual_recovery_after_failed_transaction(
    database,
    test_table,
):
    with pytest.raises(RuntimeError):
        with database.transaction() as session:
            session.execute(
                text(
                    f"""
                    INSERT INTO {test_table} (id, value)
                    VALUES (:id, :value)
                    """
                ),
                {"id": 1, "value": "rollback"},
            )

            raise RuntimeError("forced failure")

    with database.transaction() as session:
        session.execute(
            text(
                f"""
                INSERT INTO {test_table} (id, value)
                VALUES (:id, :value)
                """
            ),
            {"id": 1, "value": "recovered"},
        )

    with database.session() as session:
        result = session.execute(
            text(f"SELECT value FROM {test_table}")
        ).scalar_one()

        assert result == "recovered"