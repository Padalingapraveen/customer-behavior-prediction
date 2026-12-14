
"""Initialize and inspect the application database schema."""

import logging

from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from api.database import Base
from api.models import Customer, Prediction, Segment, Transaction

logger = logging.getLogger(__name__)

APPLICATION_TABLES = (
    Customer.__table__,
    Transaction.__table__,
    Prediction.__table__,
    Segment.__table__,
)

EXPECTED_TABLES = frozenset(
    table.name for table in APPLICATION_TABLES
)


def get_existing_tables(engine: Engine) -> set[str]:
    """Return the names of existing public database tables."""
    inspector = inspect(engine)

    return set(
        inspector.get_table_names(schema="public")
    )


def verify_schema(engine: Engine) -> None:
    """Verify required tables, columns and primary keys."""
    inspector = inspect(engine)

    existing_tables = set(
        inspector.get_table_names(schema="public")
    )

    missing_tables = EXPECTED_TABLES - existing_tables

    if missing_tables:
        raise RuntimeError(
            "Missing application tables: "
            f"{sorted(missing_tables)}"
        )

    for table in APPLICATION_TABLES:
        actual_columns = {
            column["name"]
            for column in inspector.get_columns(
                table.name,
                schema="public",
            )
        }

        expected_columns = {
            column.name for column in table.columns
        }

        if actual_columns != expected_columns:
            raise RuntimeError(
                f"Column mismatch in {table.name}: "
                f"missing={sorted(expected_columns - actual_columns)}, "
                f"unexpected={sorted(actual_columns - expected_columns)}"
            )

        actual_primary_key = set(
            inspector.get_pk_constraint(
                table.name,
                schema="public",
            )["constrained_columns"]
        )

        expected_primary_key = {
            column.name
            for column in table.primary_key.columns
        }

        if actual_primary_key != expected_primary_key:
            raise RuntimeError(
                f"Primary key mismatch in {table.name}"
            )

    logger.info("Application schema verification passed")


def initialize_schema(engine: Engine) -> None:
    """Create missing application tables without dropping data."""
    logger.info("Initializing application database schema")

    with engine.begin() as connection:
        Base.metadata.create_all(
            bind=connection,
            tables=list(APPLICATION_TABLES),
            checkfirst=True,
        )

    verify_schema(engine)

    logger.info("Application database schema initialized")
