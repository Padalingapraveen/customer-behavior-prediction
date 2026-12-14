"""Unit tests for historical database import preparation and validation."""

from datetime import date, datetime
from decimal import Decimal
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from api.schemas.prediction import PredictionRequest
from src.data.database_import import (
    CUSTOMER_COLUMNS,
    SEGMENT_COLUMNS,
    TRANSACTION_COLUMNS,
    HistoricalImportError,
    PreparedHistoricalData,
    calculate_source_revenue,
    copy_dataframe,
    ensure_empty_import_tables,
    import_historical_data,
    normalize_copy_value,
    prepare_customers,
    prepare_historical_data,
    prepare_prediction_requests,
    prepare_segments,
    prepare_transactions,
    qualified_table,
    validate_customer_keys,
    validate_prediction_date,
    verify_revenue_values,
)
from src.models.dataset import get_predictor_columns


CUTOFF = date(2011, 9, 1)


# ============================================================
# Test Fixtures
# ============================================================


@pytest.fixture(name="master_transactions")
def master_transactions() -> pd.DataFrame:
    """Provide deterministic cleaned historical transactions."""

    rows = []

    records = [
        (
            10001,
            "0001",
            "00123",
            "2011-01-01",
            5,
            10.0,
            "United Kingdom",
            "purchase",
        ),
        (
            10002,
            "0002",
            "00124",
            "2011-02-01",
            3,
            20.0,
            "France",
            "purchase",
        ),
        (
            10001,
            "C0003",
            "00123",
            "2011-03-01",
            -2,
            10.0,
            "United Kingdom",
            "return",
        ),
        (
            None,
            "0004",
            "00125",
            "2011-04-01",
            2,
            15.0,
            "Germany",
            "purchase",
        ),
        (
            10001,
            "0005",
            "00126",
            "2011-10-01",
            1,
            30.0,
            "Germany",
            "purchase",
        ),
        (
            10003,
            "0006",
            "00127",
            "2011-11-01",
            1,
            40.0,
            "Spain",
            "purchase",
        ),
    ]

    for (
        customer_id,
        invoice,
        stock_code,
        invoice_date,
        quantity,
        price,
        country,
        transaction_type,
    ) in records:

        rows.append(
            {
                "invoice": invoice,
                "stock_code": stock_code,
                "description": "Test product",
                "quantity": quantity,
                "invoice_date": pd.Timestamp(invoice_date),
                "price": price,
                "customer_id": customer_id,
                "country": country,
                "is_administrative": False,
                "is_voucher": False,
                "requires_review": False,
                "is_cancellation": transaction_type == "return",
                "has_customer_id": customer_id is not None,
                "is_valid_price": True,
                "transaction_type": transaction_type,
                "transaction_value": quantity * price,
                "is_quantity_outlier": False,
                "is_price_outlier": False,
                "is_statistical_outlier": False,
            }
        )

    frame = pd.DataFrame(
        rows,
        columns=list(TRANSACTION_COLUMNS),
    )

    frame["customer_id"] = frame["customer_id"].astype(
        "Int64"
    )

    return frame


@pytest.fixture(name="customer_transactions")
def customer_transactions(
    master_transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Return identified eligible transactions."""

    return master_transactions.loc[
        master_transactions["customer_id"].notna()
    ].copy()


@pytest.fixture(name="features")
def features() -> pd.DataFrame:
    """Provide valid historical model predictors."""

    records = []

    for customer_id in (10001, 10002):

        record = {
            "customer_id": customer_id,
            "prediction_date": CUTOFF.isoformat(),
        }

        record.update(
            {
                column: 0.0
                for column in get_predictor_columns()
            }
        )

        record.update(
            {
                "recency_days": 30,
                "frequency": 3,
                "monetary_total": 100.0,
                "monetary_average": 33.33,
                "historical_clv": 80.0,
                "average_basket_size": 4.0,
                "engagement_score": 65.0,
                "affinity_other": 1.0,
            }
        )

        records.append(record)

    return pd.DataFrame(records)


@pytest.fixture(name="segments")
def segments() -> pd.DataFrame:
    """Provide existing deterministic segment assignments."""

    return pd.DataFrame(
        {
            "customer_id": [10001, 10002],
            "prediction_date": [
                CUTOFF.isoformat(),
                CUTOFF.isoformat(),
            ],
            "cluster_id": [0, 1],
            "segment_name": [
                "High-Return Customers",
                "High-Value Active Customers",
            ],
        }
    )


@pytest.fixture(name="prepared_data")
def prepared_data(
    master_transactions: pd.DataFrame,
    customer_transactions: pd.DataFrame,
    features: pd.DataFrame,
    segments: pd.DataFrame,
) -> PreparedHistoricalData:
    """Provide completely prepared historical import data."""

    return prepare_historical_data(
        master_transactions,
        customer_transactions,
        features,
        segments,
        CUTOFF,
    )


# ============================================================
# Customer Identifier Validation
# ============================================================


def test_valid_customer_keys() -> None:
    frame = pd.DataFrame(
        {"customer_id": [10001, 10002]}
    )

    validate_customer_keys(frame, "Customers")


@pytest.mark.parametrize(
    "values",
    [
        [],
        [0, 10001],
        [-1, 10001],
        [10001, 10001],
        [10001, None],
        [10001.5, 10002.5],
        ["10001", "10002"],
        [True, False],
    ],
)
def test_invalid_customer_keys(values: list) -> None:
    frame = pd.DataFrame(
        {"customer_id": values}
    )

    with pytest.raises(ValueError):
        validate_customer_keys(
            frame,
            "Customers",
        )


def test_missing_customer_identifier() -> None:
    frame = pd.DataFrame({"country": ["France"]})

    with pytest.raises(ValueError):
        validate_customer_keys(frame, "Customers")


# ============================================================
# Prediction Date Validation
# ============================================================


def test_valid_prediction_date() -> None:
    frame = pd.DataFrame(
        {"prediction_date": ["2011-09-01"]}
    )

    result = validate_prediction_date(
        frame,
        CUTOFF,
        "Features",
    )

    assert result["prediction_date"].iloc[0] == (
        pd.Timestamp(CUTOFF)
    )


@pytest.mark.parametrize(
    "value",
    [
        "2011-08-31",
        "2011-09-02",
        "invalid-date",
        None,
    ],
)
def test_invalid_prediction_date(value: object) -> None:
    frame = pd.DataFrame(
        {"prediction_date": [value]}
    )

    with pytest.raises(ValueError):
        validate_prediction_date(
            frame,
            CUTOFF,
            "Features",
        )


def test_missing_prediction_date() -> None:
    with pytest.raises(ValueError):
        validate_prediction_date(
            pd.DataFrame({"customer_id": [10001]}),
            CUTOFF,
            "Features",
        )


def test_prediction_date_input_preservation() -> None:
    frame = pd.DataFrame(
        {"prediction_date": ["2011-09-01"]}
    )

    original = frame.copy(deep=True)

    validate_prediction_date(
        frame,
        CUTOFF,
        "Features",
    )

    pd.testing.assert_frame_equal(frame, original)


# ============================================================
# Transaction Preparation
# ============================================================


def test_transaction_preparation(
    master_transactions: pd.DataFrame,
) -> None:

    result = prepare_transactions(
        master_transactions
    )

    assert len(result) == 6

    assert tuple(result.columns) == TRANSACTION_COLUMNS

    pd.testing.assert_frame_equal(
        result,
        master_transactions,
    )


def test_anonymous_transaction_preservation(
    master_transactions: pd.DataFrame,
) -> None:

    result = prepare_transactions(
        master_transactions
    )

    assert result["customer_id"].isna().sum() == 1


def test_signed_transaction_preservation(
    master_transactions: pd.DataFrame,
) -> None:

    result = prepare_transactions(
        master_transactions
    )

    returns = result.loc[
        result["transaction_type"].eq("return")
    ]

    assert returns["quantity"].iloc[0] == -2

    assert returns["transaction_value"].iloc[0] == -20.0


def test_transaction_code_preservation(
    master_transactions: pd.DataFrame,
) -> None:

    result = prepare_transactions(
        master_transactions
    )

    assert result["invoice"].iloc[0] == "0001"

    assert result["stock_code"].iloc[0] == "00123"

    assert "C0003" in set(result["invoice"])


def test_duplicate_transactions(
    master_transactions: pd.DataFrame,
) -> None:

    invalid = pd.concat(
        [
            master_transactions.iloc[[0]],
            master_transactions,
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


def test_missing_transaction_column(
    master_transactions: pd.DataFrame,
) -> None:

    invalid = master_transactions.drop(
        columns=["invoice"]
    )

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


def test_unexpected_transaction_column(
    master_transactions: pd.DataFrame,
) -> None:

    invalid = master_transactions.assign(
        unexpected=1
    )

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


@pytest.mark.parametrize(
    "column",
    ["invoice", "stock_code", "country"],
)
def test_empty_transaction_strings(
    master_transactions: pd.DataFrame,
    column: str,
) -> None:

    invalid = master_transactions.copy()

    invalid.loc[0, column] = "   "

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


def test_invalid_transaction_customer(
    master_transactions: pd.DataFrame,
) -> None:

    invalid = master_transactions.copy()

    invalid.loc[0, "customer_id"] = -1

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


def test_invalid_customer_identification_flag(
    master_transactions: pd.DataFrame,
) -> None:

    invalid = master_transactions.copy()

    invalid.loc[0, "has_customer_id"] = False

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


def test_invalid_transaction_value(
    master_transactions: pd.DataFrame,
) -> None:

    invalid = master_transactions.copy()

    invalid.loc[0, "transaction_value"] = 99999.0

    with pytest.raises(ValueError):
        prepare_transactions(invalid)


def test_transaction_input_preservation(
    master_transactions: pd.DataFrame,
) -> None:

    original = master_transactions.copy(deep=True)

    prepare_transactions(master_transactions)

    pd.testing.assert_frame_equal(
        master_transactions,
        original,
    )


# ============================================================
# Prediction Request Preparation
# ============================================================


def test_prediction_request_preparation(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
) -> None:

    requests = prepare_prediction_requests(
        features,
        customer_transactions,
        CUTOFF,
    )

    assert len(requests) == 2

    assert isinstance(
        requests[0],
        PredictionRequest,
    )

    assert requests[0].customer_id == 10001

    assert requests[0].prediction_date == CUTOFF


def test_leakage_safe_country_resolution(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
) -> None:

    requests = prepare_prediction_requests(
        features,
        customer_transactions,
        CUTOFF,
    )

    countries = {
        request.customer_id: request.country
        for request in requests
    }

    # Customer 10001 moves to Germany after the cutoff.
    assert countries[10001] == "United Kingdom"

    assert countries[10002] == "France"


@pytest.mark.parametrize(
    "column",
    [
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    ],
)
def test_prediction_target_leakage(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
    column: str,
) -> None:

    invalid = features.assign(
        **{column: 1}
    )

    with pytest.raises(ValueError):
        prepare_prediction_requests(
            invalid,
            customer_transactions,
            CUTOFF,
        )


def test_missing_prediction_feature(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
) -> None:

    invalid = features.drop(columns=["frequency"])

    with pytest.raises(ValueError):
        prepare_prediction_requests(
            invalid,
            customer_transactions,
            CUTOFF,
        )


def test_invalid_prediction_feature(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
) -> None:

    invalid = features.copy()

    invalid.loc[0, "frequency"] = 0

    with pytest.raises(ValueError):
        prepare_prediction_requests(
            invalid,
            customer_transactions,
            CUTOFF,
        )


def test_missing_historical_country(
    features: pd.DataFrame,
    customer_transactions: pd.DataFrame,
) -> None:

    invalid = features.copy()

    invalid.loc[0, "customer_id"] = 99999

    with pytest.raises(ValueError):
        prepare_prediction_requests(
            invalid,
            customer_transactions,
            CUTOFF,
        )


# ============================================================
# Customer Preparation
# ============================================================


def test_customer_preparation(
    prepared_data: PreparedHistoricalData,
) -> None:

    assert len(prepared_data.customers) == 3

    assert tuple(
        prepared_data.customers.columns
    ) == CUSTOMER_COLUMNS

    assert set(
        prepared_data.customers["customer_id"]
    ) == {10001, 10002, 10003}


def test_customer_country_preservation(
    prepared_data: PreparedHistoricalData,
) -> None:

    countries = prepared_data.customers.set_index(
        "customer_id"
    )["country"]

    assert countries.loc[10001] == "United Kingdom"
    assert countries.loc[10002] == "France"
    assert countries.loc[10003] == "Spain"


def test_additional_historical_customer(
    prepared_data: PreparedHistoricalData,
) -> None:

    prediction_ids = {
        request.customer_id
        for request in prepared_data.prediction_requests
    }

    assert 10003 not in prediction_ids

    assert 10003 in set(
        prepared_data.customers["customer_id"]
    )


def test_duplicate_prediction_customers(
    prepared_data: PreparedHistoricalData,
) -> None:

    request = prepared_data.prediction_requests[0]

    with pytest.raises(ValueError):
        prepare_customers(
            prepared_data.transactions,
            (request, request),
        )


def test_missing_prediction_customer(
    prepared_data: PreparedHistoricalData,
) -> None:

    request = (
        prepared_data.prediction_requests[0]
        .model_copy(
            update={"customer_id": 99999}
        )
    )

    with pytest.raises(ValueError):
        prepare_customers(
            prepared_data.transactions,
            (request,),
        )


def test_no_identified_customers(
    prepared_data: PreparedHistoricalData,
) -> None:

    anonymous = prepared_data.transactions.loc[
        prepared_data.transactions["customer_id"].isna()
    ]

    with pytest.raises(ValueError):
        prepare_customers(
            anonymous,
            prepared_data.prediction_requests,
        )


# ============================================================
# Segment Preparation
# ============================================================


def test_segment_preparation(
    prepared_data: PreparedHistoricalData,
) -> None:

    assert len(prepared_data.segments) == 2

    assert tuple(
        prepared_data.segments.columns
    ) == SEGMENT_COLUMNS


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("cluster_id", -1),
        ("cluster_id", 2147483648),
        ("cluster_id", None),
        ("segment_name", ""),
        ("segment_name", "   "),
        ("segment_name", None),
        ("segment_name", 123),
        ("prediction_date", "2011-09-02"),
        ("customer_id", 99999),
    ],
)
def test_invalid_segment_values(
    prepared_data: PreparedHistoricalData,
    segments: pd.DataFrame,
    column: str,
    value: object,
) -> None:

    invalid = segments.copy()

    if column == "segment_name":
        invalid[column] = invalid[column].astype(object)

    invalid.loc[0, column] = value

    with pytest.raises(ValueError):
        prepare_segments(
            invalid,
            prepared_data.customers,
            prepared_data.prediction_requests,
            CUTOFF,
        )


def test_missing_segment_customer(
    prepared_data: PreparedHistoricalData,
    segments: pd.DataFrame,
) -> None:

    with pytest.raises(ValueError):
        prepare_segments(
            segments.iloc[:1],
            prepared_data.customers,
            prepared_data.prediction_requests,
            CUTOFF,
        )


def test_duplicate_segment_customer(
    prepared_data: PreparedHistoricalData,
    segments: pd.DataFrame,
) -> None:

    invalid = pd.concat(
        [segments, segments.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        prepare_segments(
            invalid,
            prepared_data.customers,
            prepared_data.prediction_requests,
            CUTOFF,
        )


def test_inconsistent_cluster_mapping(
    prepared_data: PreparedHistoricalData,
    segments: pd.DataFrame,
) -> None:

    invalid = segments.copy()

    invalid.loc[1, "cluster_id"] = 0

    with pytest.raises(ValueError):
        prepare_segments(
            invalid,
            prepared_data.customers,
            prepared_data.prediction_requests,
            CUTOFF,
        )


# ============================================================
# Complete Historical Preparation
# ============================================================


def test_complete_historical_preparation(
    prepared_data: PreparedHistoricalData,
) -> None:

    assert len(prepared_data.customers) == 3

    assert len(prepared_data.transactions) == 6

    assert len(prepared_data.segments) == 2

    assert len(
        prepared_data.prediction_requests
    ) == 2

    assert prepared_data.prediction_date == CUTOFF


def test_complete_input_preservation(
    master_transactions: pd.DataFrame,
    customer_transactions: pd.DataFrame,
    features: pd.DataFrame,
    segments: pd.DataFrame,
) -> None:

    frames = [
        master_transactions,
        customer_transactions,
        features,
        segments,
    ]

    originals = [
        frame.copy(deep=True)
        for frame in frames
    ]

    prepare_historical_data(
        master_transactions,
        customer_transactions,
        features,
        segments,
        CUTOFF,
    )

    for actual, expected in zip(
        frames,
        originals,
        strict=True,
    ):
        pd.testing.assert_frame_equal(
            actual,
            expected,
        )


# ============================================================
# PostgreSQL Scalar Conversion
# ============================================================


@pytest.mark.parametrize(
    ("column", "source", "expected"),
    [
        ("customer_id", pd.NA, None),
        ("customer_id", None, None),
        ("description", np.nan, None),
        ("customer_id", np.int64(10001), 10001),
        ("quantity", np.int64(-5), -5),
        ("price", np.float64(6.95), Decimal("6.95")),
        ("price", 0.0, Decimal("0.0")),
        ("transaction_value", -20.0, Decimal("-20.0")),
        ("is_cancellation", np.bool_(True), True),
        ("is_cancellation", np.bool_(False), False),
        ("invoice", "C0003", "C0003"),
        ("stock_code", "00123", "00123"),
        ("description", pd.NA, None),
        ("country", "France", "France"),
        (
            "invoice_date",
            pd.Timestamp("2011-01-01"),
            datetime(2011, 1, 1),
        ),
        (
            "prediction_date",
            pd.Timestamp("2011-09-01"),
            CUTOFF,
        ),
        ("invoice_date", pd.NaT, None),
    ],
)
def test_normalize_copy_value(
    column: str,
    source: object,
    expected: object,
) -> None:

    actual = normalize_copy_value(
        source,
        column,
    )

    assert actual == expected

    assert type(actual) is type(expected)


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf")],
)
def test_nonfinite_monetary_conversion(
    value: float,
) -> None:

    with pytest.raises(ValueError):
        normalize_copy_value(
            value,
            "price",
        )


# ============================================================
# Revenue Verification
# ============================================================


def test_source_revenue_calculation(
    master_transactions: pd.DataFrame,
) -> None:

    result = calculate_source_revenue(
        master_transactions
    )

    assert result == {
        "gross_revenue": 210.0,
        "return_value": 20.0,
        "net_revenue": 190.0,
    }


def test_historical_revenue_calculation(
    master_transactions: pd.DataFrame,
) -> None:

    historical = master_transactions.loc[
        master_transactions["invoice_date"]
        < pd.Timestamp(CUTOFF)
    ]

    result = calculate_source_revenue(
        historical
    )

    assert result == {
        "gross_revenue": 140.0,
        "return_value": 20.0,
        "net_revenue": 120.0,
    }


def test_matching_revenue_values() -> None:

    expected = {
        "gross_revenue": 100.0,
        "return_value": 20.0,
        "net_revenue": 80.0,
    }

    verify_revenue_values(
        expected.copy(),
        expected,
    )


def test_revenue_float_tolerance() -> None:

    verify_revenue_values(
        {"net_revenue": 80.00001},
        {"net_revenue": 80.0},
    )


@pytest.mark.parametrize(
    "actual",
    [
        79.0,
        81.0,
        float("nan"),
        float("inf"),
    ],
)
def test_revenue_mismatch(actual: float) -> None:

    with pytest.raises(HistoricalImportError):
        verify_revenue_values(
            {"net_revenue": actual},
            {"net_revenue": 80.0},
        )


# ============================================================
# Database Guards and COPY Validation
# ============================================================


def test_invalid_copy_destination(
    prepared_data: PreparedHistoricalData,
) -> None:

    with pytest.raises(ValueError):
        copy_dataframe(
            MagicMock(),
            "test_schema",
            "predictions",
            prepared_data.customers,
            CUSTOMER_COLUMNS,
        )


@pytest.mark.parametrize(
    "chunk_size",
    [0, -1, 1.5, True, None],
)
def test_invalid_copy_chunk_size(
    prepared_data: PreparedHistoricalData,
    chunk_size: object,
) -> None:

    with pytest.raises(ValueError):
        copy_dataframe(
            MagicMock(),
            "test_schema",
            "customers",
            prepared_data.customers,
            CUSTOMER_COLUMNS,
            chunk_size,
        )


def test_empty_copy_dataset(
    prepared_data: PreparedHistoricalData,
) -> None:

    with pytest.raises(ValueError):
        copy_dataframe(
            MagicMock(),
            "test_schema",
            "customers",
            prepared_data.customers.iloc[:0],
            CUSTOMER_COLUMNS,
        )


def test_invalid_copy_columns(
    prepared_data: PreparedHistoricalData,
) -> None:

    with pytest.raises(ValueError):
        copy_dataframe(
            MagicMock(),
            "test_schema",
            "customers",
            prepared_data.customers.drop(
                columns=["country"]
            ),
            CUSTOMER_COLUMNS,
        )


def test_invalid_qualified_table() -> None:

    with pytest.raises(ValueError):
        qualified_table(
            MagicMock(),
            "test_schema",
            "unknown_table",
        )


@pytest.mark.parametrize(
    "schema",
    ["", "   ", None],
)
def test_invalid_database_schema(
    schema: object,
) -> None:

    with pytest.raises(ValueError):
        qualified_table(
            MagicMock(),
            schema,
            "customers",
        )


def test_empty_table_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setattr(
        "src.data.database_import.get_import_table_counts",
        lambda connection, schema: {
            "customers": 0,
            "transactions": 0,
            "segments": 0,
            "predictions": 0,
        },
    )

    ensure_empty_import_tables(
        MagicMock(),
        "test_schema",
    )


@pytest.mark.parametrize(
    "occupied_table",
    [
        "customers",
        "transactions",
        "segments",
        "predictions",
    ],
)
def test_occupied_table_guard(
    monkeypatch: pytest.MonkeyPatch,
    occupied_table: str,
) -> None:

    counts = {
        "customers": 0,
        "transactions": 0,
        "segments": 0,
        "predictions": 0,
    }

    counts[occupied_table] = 1

    monkeypatch.setattr(
        "src.data.database_import.get_import_table_counts",
        lambda connection, schema: counts,
    )

    with pytest.raises(HistoricalImportError):
        ensure_empty_import_tables(
            MagicMock(),
            "test_schema",
        )


def test_invalid_prepared_data() -> None:

    with pytest.raises(TypeError):
        import_historical_data(
            MagicMock(),
            None,
            schema="test_schema",
        )


def test_unsupported_database_dialect(
    prepared_data: PreparedHistoricalData,
) -> None:

    engine = MagicMock()

    engine.dialect.name = "sqlite"

    with pytest.raises(ValueError):
        import_historical_data(
            engine,
            prepared_data,
            schema="test_schema",
        )


def test_unsupported_database_driver(
    prepared_data: PreparedHistoricalData,
) -> None:

    engine = MagicMock()

    engine.dialect.name = "postgresql"
    engine.dialect.driver = "psycopg2"

    with pytest.raises(ValueError):
        import_historical_data(
            engine,
            prepared_data,
            schema="test_schema",
        )
