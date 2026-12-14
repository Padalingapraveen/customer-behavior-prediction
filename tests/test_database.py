"""Unit tests for database connection and session management."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from api.database import (
    Base,
    DatabaseManager,
    build_engine,
    build_session_factory,
    create_database_manager,
)
from api.settings import (
    BackendSettings,
    build_backend_settings,
)


@pytest.fixture
def settings() -> BackendSettings:
    """Return synthetic validated backend settings."""

    config: dict[str, Any] = {
        "api": {
            "host": "127.0.0.1",
            "port": 8000,
            "performance_targets": {
                "p95_latency_ms": 400,
            },
            "batch": {
                "max_rows": 10000,
                "max_upload_bytes": 10485760,
            },
        },
        "database": {
            "pool_size": 5,
            "max_overflow": 5,
            "pool_timeout_seconds": 10,
            "connect_timeout_seconds": 5,
        },
    }

    environment = {
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "5432",
        "POSTGRES_DB": "test_database",
        "POSTGRES_USER": "test_user",
        "POSTGRES_PASSWORD": "synthetic_password",
    }

    return build_backend_settings(
        config,
        environment,
    )


@pytest.fixture
def manager(settings: BackendSettings):
    """Create a database manager with mocked dependencies."""

    engine = MagicMock()
    factory = MagicMock()
    session = MagicMock(spec=Session)

    factory.return_value = session

    with (
        patch(
            "api.database.build_engine",
            return_value=engine,
        ),
        patch(
            "api.database.build_session_factory",
            return_value=factory,
        ),
    ):
        instance = DatabaseManager(settings)

        yield instance, engine, factory, session


def test_declarative_base():
    assert Base.metadata is not None


def test_build_engine(settings):
    with patch("api.database.create_engine") as mocked:
        engine = build_engine(settings)

    assert engine is mocked.return_value

    args, kwargs = mocked.call_args

    assert args[0].drivername == "postgresql+psycopg"
    assert args[0].database == "test_database"

    assert kwargs["pool_size"] == 5
    assert kwargs["max_overflow"] == 5
    assert kwargs["pool_timeout"] == 10
    assert kwargs["pool_pre_ping"] is True
    assert kwargs["echo"] is False
    assert kwargs["hide_parameters"] is True

    assert kwargs["connect_args"] == {
        "connect_timeout": 5,
    }


def test_build_session_factory():
    engine = MagicMock()

    with patch("api.database.sessionmaker") as mocked:
        factory = build_session_factory(engine)

    assert factory is mocked.return_value

    mocked.assert_called_once_with(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


def test_manager_initialization(settings):
    with (
        patch("api.database.build_engine") as engine,
        patch(
            "api.database.build_session_factory"
        ) as factory,
    ):
        instance = DatabaseManager(settings)

    engine.assert_called_once_with(settings)

    factory.assert_called_once_with(
        engine.return_value
    )

    assert instance.engine is engine.return_value


def test_engine_property(manager):
    instance, engine, _, _ = manager

    assert instance.engine is engine


def test_create_session(manager):
    instance, _, factory, session = manager

    result = instance.create_session()

    assert result is session
    factory.assert_called_once_with()


def test_independent_sessions(manager):
    instance, _, factory, _ = manager

    first = MagicMock(spec=Session)
    second = MagicMock(spec=Session)

    factory.side_effect = [first, second]

    assert instance.create_session() is first
    assert instance.create_session() is second

    assert factory.call_count == 2


def test_session_cleanup(manager):
    instance, _, _, session = manager

    with instance.session() as result:
        assert result is session

        session.close.assert_not_called()

    session.close.assert_called_once_with()

    session.commit.assert_not_called()


def test_session_cleanup_after_error(manager):
    instance, _, _, session = manager

    with pytest.raises(RuntimeError, match="test failure"):
        with instance.session():
            raise RuntimeError("test failure")

    session.close.assert_called_once_with()


def test_transaction_commit(manager):
    instance, _, _, session = manager

    with instance.transaction() as result:
        assert result is session

        session.commit.assert_not_called()

    session.commit.assert_called_once_with()
    session.rollback.assert_not_called()
    session.close.assert_called_once_with()


def test_transaction_rollback(manager):
    instance, _, _, session = manager

    with pytest.raises(ValueError, match="invalid data"):
        with instance.transaction():
            raise ValueError("invalid data")

    session.commit.assert_not_called()
    session.rollback.assert_called_once_with()
    session.close.assert_called_once_with()


def test_transaction_commit_failure(manager):
    instance, _, _, session = manager

    session.commit.side_effect = RuntimeError(
        "commit failed"
    )

    with pytest.raises(RuntimeError, match="commit failed"):
        with instance.transaction():
            pass

    session.commit.assert_called_once_with()
    session.rollback.assert_called_once_with()
    session.close.assert_called_once_with()


def test_transaction_keyboard_interrupt(manager):
    instance, _, _, session = manager

    with pytest.raises(KeyboardInterrupt):
        with instance.transaction():
            raise KeyboardInterrupt

    session.commit.assert_not_called()
    session.rollback.assert_called_once_with()
    session.close.assert_called_once_with()


def test_health_check_success(manager):
    instance, engine, _, _ = manager

    connection = (
        engine.connect.return_value
        .__enter__.return_value
    )

    connection.execute.return_value.scalar_one.return_value = 1

    assert instance.check_health() is True

    query = connection.execute.call_args.args[0]

    assert str(query) == "SELECT 1"

    engine.connect.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("result", [0, 2, None])
def test_unexpected_health_response(manager, result):
    instance, engine, _, _ = manager

    connection = (
        engine.connect.return_value
        .__enter__.return_value
    )

    connection.execute.return_value.scalar_one.return_value = (
        result
    )

    assert instance.check_health() is False


def test_health_connection_failure(manager):
    instance, engine, _, _ = manager

    engine.connect.side_effect = OperationalError(
        None,
        None,
        Exception("connection unavailable"),
    )

    assert instance.check_health() is False


def test_health_query_failure(manager):
    instance, engine, _, _ = manager

    connection = (
        engine.connect.return_value
        .__enter__.return_value
    )

    connection.execute.side_effect = OperationalError(
        "SELECT 1",
        None,
        Exception("query failed"),
    )

    assert instance.check_health() is False

    engine.connect.return_value.__exit__.assert_called_once()


def test_health_error_does_not_log_credentials(
    manager,
    caplog,
):
    instance, engine, _, _ = manager

    secret = "synthetic_sensitive_password"

    engine.connect.side_effect = OperationalError(
        None,
        None,
        Exception(secret),
    )

    assert instance.check_health() is False

    assert secret not in caplog.text
    assert "Database health check failed" in caplog.text


def test_dispose(manager):
    instance, engine, _, _ = manager

    instance.dispose()

    engine.dispose.assert_called_once_with()


def test_create_manager_with_explicit_settings(settings):
    with (
        patch("api.database.DatabaseManager") as mocked,
        patch("api.database.load_backend_settings") as loader,
    ):
        result = create_database_manager(settings)

    mocked.assert_called_once_with(settings)
    loader.assert_not_called()

    assert result is mocked.return_value


def test_create_manager_with_default_settings(settings):
    with (
        patch(
            "api.database.load_backend_settings",
            return_value=settings,
        ) as loader,
        patch("api.database.DatabaseManager") as mocked,
    ):
        result = create_database_manager()

    loader.assert_called_once_with()
    mocked.assert_called_once_with(settings)

    assert result is mocked.return_value