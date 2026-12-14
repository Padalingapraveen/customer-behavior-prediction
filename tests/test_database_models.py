
"""Unit tests for application database model definitions."""

import pytest
from sqlalchemy import CheckConstraint, UniqueConstraint
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateTable

from api.database import Base
from api.models import Customer, Prediction, Segment, Transaction


@pytest.mark.parametrize(
    "model,table_name",
    [
        (Customer, "customers"),
        (Transaction, "transactions"),
        (Prediction, "predictions"),
        (Segment, "segments"),
    ],
)
def test_table_names(model, table_name):
    """Verify the required application table names."""
    assert model.__tablename__ == table_name
    assert table_name in Base.metadata.tables


@pytest.mark.parametrize(
    "model,column_name",
    [
        (Customer, "customer_id"),
        (Transaction, "transaction_id"),
        (Prediction, "prediction_id"),
        (Segment, "segment_id"),
    ],
)
def test_primary_keys(model, column_name):
    """Verify primary key definitions."""
    assert list(model.__table__.primary_key.columns.keys()) == [
        column_name
    ]


@pytest.mark.parametrize(
    "model",
    [Transaction, Prediction, Segment],
)
def test_customer_foreign_keys(model):
    """Verify customer referential integrity."""
    foreign_keys = model.__table__.c.customer_id.foreign_keys

    assert len(foreign_keys) == 1

    foreign_key = next(iter(foreign_keys))

    assert foreign_key.target_fullname == "customers.customer_id"
    assert foreign_key.ondelete == "RESTRICT"


def test_customer_id_not_generated():
    """Preserve original customer identifiers."""
    assert Customer.__table__.c.customer_id.autoincrement is False


def test_anonymous_transaction_supported():
    """Allow transactions without identified customers."""
    assert Transaction.__table__.c.customer_id.nullable


def test_nullable_description():
    """Preserve missing product descriptions."""
    assert Transaction.__table__.c.description.nullable


def test_prediction_requires_customer():
    """Require a customer for every prediction."""
    assert not Prediction.__table__.c.customer_id.nullable


def test_segment_requires_customer():
    """Require a customer for every segment assignment."""
    assert not Segment.__table__.c.customer_id.nullable


def test_invoice_is_not_unique():
    """Allow multiple product lines within one invoice."""
    assert not Transaction.__table__.c.invoice.unique


def test_transaction_columns():
    """Preserve the complete cleaned transaction contract."""
    expected = {
        "transaction_id",
        "customer_id",
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "country",
        "is_administrative",
        "is_voucher",
        "requires_review",
        "is_cancellation",
        "has_customer_id",
        "is_valid_price",
        "transaction_type",
        "transaction_value",
        "is_quantity_outlier",
        "is_price_outlier",
        "is_statistical_outlier",
    }

    assert set(Transaction.__table__.columns.keys()) == expected


def test_prediction_provenance():
    """Require separate classifier and regressor provenance."""
    columns = Prediction.__table__.c

    for name in (
        "churn_model_name",
        "churn_experiment_id",
        "clv_model_name",
        "clv_experiment_id",
    ):
        assert name in columns
        assert not columns[name].nullable


def test_prediction_constraints():
    """Verify prediction validation constraints."""
    names = {
        constraint.name
        for constraint in Prediction.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert names == {
        "ck_predictions_probability_range",
        "ck_predictions_threshold_range",
        "ck_predictions_binary_class",
        "ck_predictions_class_consistency",
        "ck_predictions_positive_horizon",
    }


def test_segment_uniqueness():
    """Prevent duplicate assignments at the same cutoff."""
    constraints = [
        constraint
        for constraint in Segment.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    ]

    assert len(constraints) == 1

    assert set(constraints[0].columns.keys()) == {
        "customer_id",
        "prediction_date",
    }


def test_customer_relationships():
    """Verify bidirectional ORM relationships."""
    configure_mappers()

    assert set(Customer.__mapper__.relationships.keys()) == {
        "transactions",
        "predictions",
        "segments",
    }

    assert Transaction.customer.property.back_populates == (
        "transactions"
    )

    assert Prediction.customer.property.back_populates == (
        "predictions"
    )

    assert Segment.customer.property.back_populates == (
        "segments"
    )


@pytest.mark.parametrize(
    "model",
    [Customer, Transaction, Prediction, Segment],
)
def test_postgresql_ddl_compilation(model):
    """Verify PostgreSQL-compatible table definitions."""
    ddl = str(
        CreateTable(model.__table__).compile(
            dialect=postgresql.dialect()
        )
    )

    assert f"CREATE TABLE {model.__tablename__}" in ddl
    assert "PRIMARY KEY" in ddl
