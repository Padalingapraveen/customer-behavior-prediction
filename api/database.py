"""Database connection, session and transaction management."""

import logging
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from api.settings import BackendSettings, load_backend_settings


logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Declarative base for application database models."""


def build_engine(settings: BackendSettings) -> Engine:
    """Create a configured PostgreSQL SQLAlchemy engine."""

    pool = settings.database

    return create_engine(
        settings.credentials.build_url(),
        pool_size=pool.pool_size,
        max_overflow=pool.max_overflow,
        pool_timeout=pool.pool_timeout_seconds,
        pool_pre_ping=True,
        connect_args={
            "connect_timeout": pool.connect_timeout_seconds,
        },
        echo=False,
        hide_parameters=True,
    )


def build_session_factory(
    engine: Engine,
) -> sessionmaker[Session]:
    """Create a session factory bound to the database engine."""

    return sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


class DatabaseManager:
    """Manage database connections and transaction lifecycles."""

    def __init__(self, settings: BackendSettings) -> None:
        """Initialize the engine and session factory."""

        self._engine = build_engine(settings)
        self._session_factory = build_session_factory(
            self._engine
        )

        logger.info("Database manager initialized")

    @property
    def engine(self) -> Engine:
        """Return the configured database engine."""

        return self._engine

    def create_session(self) -> Session:
        """Create an independent database session."""

        return self._session_factory()

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Provide a session with automatic resource cleanup."""

        session = self.create_session()

        try:
            yield session
        finally:
            session.close()

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Commit successful transactions and roll back failures."""

        with self.session() as session:
            try:
                yield session
                session.commit()

            except BaseException:
                session.rollback()

                logger.warning(
                    "Database transaction rolled back"
                )

                raise

    def check_health(self) -> bool:
        """Check whether the database accepts SQL queries."""

        try:
            with self._engine.connect() as connection:
                result = connection.execute(
                    text("SELECT 1")
                ).scalar_one()

                if result != 1:
                    logger.warning(
                        "Unexpected database health response"
                    )
                    return False

                return True

        except SQLAlchemyError:
            logger.warning("Database health check failed")
            return False

    def dispose(self) -> None:
        """Release the database connection pool."""

        self._engine.dispose()

        logger.info("Database connection pool disposed")


def create_database_manager(
    settings: BackendSettings | None = None,
) -> DatabaseManager:
    """Create a database manager using validated settings."""

    if settings is None:
        settings = load_backend_settings()

    return DatabaseManager(settings)