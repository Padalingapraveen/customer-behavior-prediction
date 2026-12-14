
"""SQLAlchemy ORM models for the customer behavior platform."""

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.database import Base


class Customer(Base):
    """Represent an identified retail customer."""

    __tablename__ = "customers"

    __table_args__ = (
        CheckConstraint(
            "customer_id > 0",
            name="ck_customers_positive_id",
        ),
    )

    customer_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=False,
    )

    country: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    transactions: Mapped[list["Transaction"]] = relationship(
        back_populates="customer",
        passive_deletes="all",
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="customer",
        passive_deletes="all",
    )

    segments: Mapped[list["Segment"]] = relationship(
        back_populates="customer",
        passive_deletes="all",
    )


class Transaction(Base):
    """Represent a cleaned historical invoice line item."""

    __tablename__ = "transactions"

    __table_args__ = (
        Index(
            "ix_transactions_customer_date",
            "customer_id",
            "invoice_date",
        ),
        CheckConstraint(
            "has_customer_id = (customer_id IS NOT NULL)",
            name="ck_transactions_customer_consistency",
        ),
    )

    transaction_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    customer_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "customers.customer_id",
            ondelete="RESTRICT",
        ),
        nullable=True,
    )

    invoice: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        index=True,
    )

    stock_code: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        index=True,
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    quantity: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    invoice_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        index=True,
    )

    price: Mapped[Decimal] = mapped_column(
        Numeric(),
        nullable=False,
    )

    country: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    is_administrative: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    is_voucher: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    requires_review: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    is_cancellation: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    has_customer_id: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    is_valid_price: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    transaction_type: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    transaction_value: Mapped[Decimal] = mapped_column(
        Numeric(),
        nullable=False,
    )

    is_quantity_outlier: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    is_price_outlier: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    is_statistical_outlier: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    customer: Mapped["Customer | None"] = relationship(
        back_populates="transactions",
    )


class Prediction(Base):
    """Persist customer predictions with model provenance."""

    __tablename__ = "predictions"

    __table_args__ = (
        CheckConstraint(
            "churn_probability >= 0 "
            "AND churn_probability <= 1",
            name="ck_predictions_probability_range",
        ),
        CheckConstraint(
            "churn_threshold > 0 "
            "AND churn_threshold < 1",
            name="ck_predictions_threshold_range",
        ),
        CheckConstraint(
            "churn_class IN (0, 1)",
            name="ck_predictions_binary_class",
        ),
        CheckConstraint(
            "(churn_probability >= churn_threshold "
            "AND churn_class = 1) OR "
            "(churn_probability < churn_threshold "
            "AND churn_class = 0)",
            name="ck_predictions_class_consistency",
        ),
        CheckConstraint(
            "prediction_horizon_days > 0",
            name="ck_predictions_positive_horizon",
        ),
        Index(
            "ix_predictions_customer_date",
            "customer_id",
            "prediction_date",
        ),
        Index(
            "ix_predictions_date_probability",
            "prediction_date",
            "churn_probability",
        ),
    )

    prediction_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "customers.customer_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )

    prediction_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    prediction_horizon_days: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    churn_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    churn_threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    churn_class: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    predicted_clv: Mapped[Decimal] = mapped_column(
        Numeric(),
        nullable=False,
    )

    churn_model_name: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    churn_experiment_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    clv_model_name: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    clv_experiment_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    customer: Mapped["Customer"] = relationship(
        back_populates="predictions",
    )


class Segment(Base):
    """Persist customer segmentation assignments."""

    __tablename__ = "segments"

    __table_args__ = (
        CheckConstraint(
            "cluster_id >= 0",
            name="ck_segments_nonnegative_cluster",
        ),
        UniqueConstraint(
            "customer_id",
            "prediction_date",
            name="uq_segments_customer_date",
        ),
        Index(
            "ix_segments_date_cluster",
            "prediction_date",
            "cluster_id",
        ),
    )

    segment_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "customers.customer_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )

    prediction_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    cluster_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    segment_name: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    customer: Mapped["Customer"] = relationship(
        back_populates="segments",
    )
