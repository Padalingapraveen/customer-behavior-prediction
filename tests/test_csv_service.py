"""Verify CSV upload parsing and customer feature validation."""

import csv
from datetime import date
from io import StringIO
from typing import Any

import pytest

from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    PredictionRequest,
)
from api.services.csv_service import (
    REQUIRED_CSV_COLUMNS,
    CSVLimitError,
    CSVPredictionService,
    CSVValidationError,
    convert_csv_value,
    decode_csv,
    validate_filename,
    validate_headers,
)
from api.settings import BatchSettings


@pytest.fixture
def service() -> CSVPredictionService:
    """Create a CSV service with controlled test limits."""

    return CSVPredictionService(
        BatchSettings(
            max_rows=10,
            max_upload_bytes=1048576,
        )
    )


@pytest.fixture
def payload() -> dict[str, Any]:
    """Return a valid synthetic customer record."""

    return {
        "customer_id": 12347,
        "prediction_date": "2011-09-01",
        "recency_days": 30,
        "frequency": 12,
        "monetary_total": 1500.0,
        "monetary_average": 125.0,
        "historical_clv": 1400.0,
        "average_basket_size": 8.0,
        "purchase_frequency_trend": 0.1,
        "purchase_gap_variance": 25.0,
        "return_rate": 0.02,
        "seasonal_concentration": 0.35,
        "discount_sensitivity": 0.15,
        "engagement_score": 70.0,
        "affinity_seasonal": 0.1,
        "affinity_toys_games": 0.1,
        "affinity_bags_accessories": 0.1,
        "affinity_kitchen_dining": 0.2,
        "affinity_garden_outdoor": 0.05,
        "affinity_home_decor": 0.25,
        "affinity_gifts_stationery": 0.1,
        "affinity_other": 0.1,
        "country": "United Kingdom",
    }


def build_csv(
    records: list[dict[str, Any]],
    headers: tuple[str, ...] = REQUIRED_CSV_COLUMNS,
) -> bytes:
    """Generate CSV bytes from controlled customer records."""

    stream = StringIO(newline="")

    writer = csv.DictWriter(
        stream,
        fieldnames=headers,
        extrasaction="ignore",
    )

    writer.writeheader()
    writer.writerows(records)

    return stream.getvalue().encode("utf-8")


def test_required_columns() -> None:
    """Verify the complete CSV feature contract."""

    assert len(REQUIRED_CSV_COLUMNS) == 23

    assert REQUIRED_CSV_COLUMNS == (
        "customer_id",
        "prediction_date",
        *MODEL_FEATURE_COLUMNS,
    )


@pytest.mark.parametrize(
    "filename",
    [
        "customers.csv",
        "customers.CSV",
        "customer records.csv",
        "customer_data_2026.csv",
        " customers.csv ",
    ],
)
def test_valid_filename(filename: str) -> None:
    """Accept supported CSV filenames."""

    assert validate_filename(filename) == filename.strip()


@pytest.mark.parametrize(
    "filename",
    [
        "",
        " ",
        ".csv",
        "customers.xlsx",
        "customers.txt",
        "customers.json",
        "customers.csv.exe",
        "../customers.csv",
        "folder/customers.csv",
        "folder\\customers.csv",
        "customers\x00.csv",
        "customers\n.csv",
        "customers\x7f.csv",
        None,
        123,
    ],
)
def test_invalid_filename(filename: Any) -> None:
    """Reject unsupported or unsafe filenames."""

    with pytest.raises(CSVValidationError):
        validate_filename(filename)


def test_valid_decoding() -> None:
    """Decode valid UTF-8 content."""

    assert decode_csv(b"a,b\n1,2", 100) == "a,b\n1,2"


def test_utf8_bom_decoding() -> None:
    """Remove the optional UTF-8 byte-order mark."""

    content = "a,b\n1,2".encode("utf-8-sig")

    assert decode_csv(content, 100) == "a,b\n1,2"


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b" ",
        b"\n\r\t",
        b"\xef\xbb\xbf",
        b"\xff\xfe\xff",
        b"a,b\x00",
        "not bytes",
        None,
    ],
)
def test_invalid_content(content: Any) -> None:
    """Reject invalid or empty upload content."""

    with pytest.raises(CSVValidationError):
        decode_csv(content, 100)


def test_exact_size_limit() -> None:
    """Accept content at the configured byte limit."""

    content = b"12345"

    assert decode_csv(content, 5) == "12345"


def test_upload_size_exceeded() -> None:
    """Reject content larger than the configured limit."""

    with pytest.raises(
        CSVLimitError,
        match="upload size limit",
    ):
        decode_csv(b"123456", 5)


def test_valid_headers() -> None:
    """Accept the complete expected header."""

    validate_headers(
        list(REQUIRED_CSV_COLUMNS)
    )


def test_reordered_headers() -> None:
    """Accept different header ordering."""

    validate_headers(
        list(reversed(REQUIRED_CSV_COLUMNS))
    )


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [""],
        [" "],
        ["customer_id", "customer_id"],
        ["customer_id"],
        list(REQUIRED_CSV_COLUMNS) + ["future_clv"],
        list(REQUIRED_CSV_COLUMNS) + ["churn_label"],
    ],
)
def test_invalid_headers(headers: list[str]) -> None:
    """Reject incomplete, duplicate and unexpected headers."""

    with pytest.raises(CSVValidationError):
        validate_headers(headers)


@pytest.mark.parametrize(
    "column,value,expected",
    [
        ("customer_id", "12347", 12347),
        ("frequency", "12", 12),
        ("recency_days", "0", 0),
        ("frequency", "+12", 12),
        ("frequency", " 12 ", 12),
        ("monetary_total", "1500.0", 1500.0),
        ("historical_clv", "-25.5", -25.5),
        ("purchase_frequency_trend", "-0.2", -0.2),
        ("monetary_total", "1.5e3", 1500.0),
        ("return_rate", ".02", 0.02),
        ("monetary_total", "1500.", 1500.0),
        ("country", " France ", "France"),
        ("prediction_date", "2011-09-01", "2011-09-01"),
    ],
)
def test_value_conversion(
    column: str,
    value: str,
    expected: Any,
) -> None:
    """Convert CSV strings into explicit Python types."""

    result = convert_csv_value(
        column,
        value,
        2,
    )

    assert result == expected

    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "column,value",
    [
        ("customer_id", ""),
        ("frequency", " "),
        ("frequency", "12.5"),
        ("frequency", "12.0"),
        ("frequency", "True"),
        ("frequency", "1e2"),
        ("frequency", "1_000"),
        ("frequency", "abc"),
        ("monetary_total", "NaN"),
        ("monetary_total", "Infinity"),
        ("monetary_total", "-Infinity"),
        ("monetary_total", "abc"),
        ("monetary_total", "1,500"),
        ("monetary_total", "1_500"),
        ("country", ""),
        ("unknown_column", "1"),
    ],
)
def test_invalid_value_conversion(
    column: str,
    value: str,
) -> None:
    """Reject unsupported numeric and empty CSV values."""

    with pytest.raises(CSVValidationError):
        convert_csv_value(
            column,
            value,
            2,
        )


def test_single_record(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Parse one valid customer record."""

    requests = service.parse(
        "customers.csv",
        build_csv([payload]),
    )

    assert len(requests) == 1

    request = requests[0]

    assert isinstance(request, PredictionRequest)

    assert request.customer_id == 12347

    assert request.prediction_date == date(2011, 9, 1)

    assert request == PredictionRequest.model_validate(
        payload
    )


def test_multiple_records(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Preserve the original order of customer records."""

    records = [
        {
            **payload,
            "customer_id": customer_id,
        }
        for customer_id in [12349, 12347, 12348]
    ]

    requests = service.parse(
        "customers.csv",
        build_csv(records),
    )

    assert [
        request.customer_id
        for request in requests
    ] == [12349, 12347, 12348]


def test_reordered_csv(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Parse valid CSV columns in any order."""

    requests = service.parse(
        "customers.csv",
        build_csv(
            [payload],
            tuple(reversed(REQUIRED_CSV_COLUMNS)),
        ),
    )

    assert requests[0] == (
        PredictionRequest.model_validate(payload)
    )


def test_utf8_bom_csv(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Accept CSV files containing a UTF-8 BOM."""

    content = (
        b"\xef\xbb\xbf"
        + build_csv([payload])
    )

    requests = service.parse(
        "customers.csv",
        content,
    )

    assert len(requests) == 1


def test_unicode_country(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Preserve valid Unicode text."""

    payload["country"] = "Côte d'Ivoire"

    requests = service.parse(
        "customers.csv",
        build_csv([payload]),
    )

    assert requests[0].country == "Côte d'Ivoire"


def test_quoted_country(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Support correctly quoted CSV values containing commas."""

    payload["country"] = "Country, Region"

    requests = service.parse(
        "customers.csv",
        build_csv([payload]),
    )

    assert requests[0].country == "Country, Region"


def test_duplicate_customers_preserved(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Preserve repeated prediction requests for one customer."""

    requests = service.parse(
        "customers.csv",
        build_csv([payload, payload]),
    )

    assert len(requests) == 2

    assert requests[0] == requests[1]


def test_header_only(
    service: CSVPredictionService,
) -> None:
    """Reject CSV files without customer records."""

    with pytest.raises(
        CSVValidationError,
        match="no customer records",
    ):
        service.parse(
            "customers.csv",
            build_csv([]),
        )


def test_missing_column(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Reject CSV files missing a required predictor."""

    headers = tuple(
        column
        for column in REQUIRED_CSV_COLUMNS
        if column != "country"
    )

    with pytest.raises(
        CSVValidationError,
        match="Missing required CSV columns",
    ):
        service.parse(
            "customers.csv",
            build_csv([payload], headers),
        )


@pytest.mark.parametrize(
    "column",
    [
        "churn_label",
        "future_clv",
        "next_purchase_days",
        "next_purchase_category",
    ],
)
def test_target_columns_rejected(
    service: CSVPredictionService,
    payload: dict[str, Any],
    column: str,
) -> None:
    """Prevent future target information from entering inference."""

    payload[column] = 1

    headers = (
        *REQUIRED_CSV_COLUMNS,
        column,
    )

    with pytest.raises(
        CSVValidationError,
        match="unexpected columns",
    ):
        service.parse(
            "customers.csv",
            build_csv([payload], headers),
        )


@pytest.mark.parametrize(
    "column,value",
    [
        ("customer_id", 0),
        ("customer_id", 9223372036854775808),
        ("prediction_date", "invalid"),
        ("prediction_date", "2023-02-29"),
        ("prediction_date", "20110901"),
        ("frequency", 0),
        ("frequency", -1),
        ("recency_days", -1),
        ("monetary_total", -10.0),
        ("monetary_average", -1.0),
        ("average_basket_size", -1.0),
        ("purchase_gap_variance", -1.0),
        ("return_rate", -0.1),
        ("seasonal_concentration", 1.1),
        ("discount_sensitivity", -0.1),
        ("engagement_score", 101.0),
        ("affinity_other", 1.1),
        ("historical_clv", "1e999"),
    ],
)
def test_invalid_customer_features(
    service: CSVPredictionService,
    payload: dict[str, Any],
    column: str,
    value: Any,
) -> None:
    """Reject values violating the strict prediction schema."""

    payload[column] = value

    with pytest.raises(
        CSVValidationError,
        match=rf"Row 2: invalid value for {column}",
    ):
        service.parse(
            "customers.csv",
            build_csv([payload]),
        )


def test_missing_cell(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Reject empty required cells."""

    payload["country"] = ""

    with pytest.raises(
        CSVValidationError,
        match="Row 2: missing value for country",
    ):
        service.parse(
            "customers.csv",
            build_csv([payload]),
        )


def test_short_row(
    service: CSVPredictionService,
) -> None:
    """Reject records containing too few columns."""

    content = (
        build_csv([])
        + b"12347,2011-09-01\n"
    )

    with pytest.raises(
        CSVValidationError,
        match="incorrect number of columns",
    ):
        service.parse(
            "customers.csv",
            content,
        )


def test_long_row(
    service: CSVPredictionService,
) -> None:
    """Reject records containing too many columns."""

    content = (
        build_csv([])
        + (
            ",".join(["1"] * 24) + "\n"
        ).encode("utf-8")
    )

    with pytest.raises(
        CSVValidationError,
        match="incorrect number of columns",
    ):
        service.parse(
            "customers.csv",
            content,
        )


def test_blank_record(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Reject blank records rather than silently dropping them."""

    content = (
        build_csv([payload])
        + b"\n"
    )

    with pytest.raises(
        CSVValidationError,
        match="incorrect number of columns",
    ):
        service.parse(
            "customers.csv",
            content,
        )


def test_malformed_csv(
    service: CSVPredictionService,
) -> None:
    """Reject malformed quoted CSV records."""

    content = (
        build_csv([])
        + b'"unclosed quoted field'
    )

    with pytest.raises(
        CSVValidationError,
        match="malformed records",
    ):
        service.parse(
            "customers.csv",
            content,
        )


def test_second_row_failure(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Reject the entire batch if a later record is invalid."""

    invalid = {
        **payload,
        "frequency": 0,
    }

    with pytest.raises(
        CSVValidationError,
        match="Row 3: invalid value for frequency",
    ):
        service.parse(
            "customers.csv",
            build_csv([payload, invalid]),
        )


def test_exact_row_limit(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Accept exactly the configured maximum record count."""

    requests = service.parse(
        "customers.csv",
        build_csv([payload] * 10),
    )

    assert len(requests) == 10


def test_row_limit_exceeded(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Reject uploads exceeding the maximum record count."""

    with pytest.raises(
        CSVLimitError,
        match="row limit",
    ):
        service.parse(
            "customers.csv",
            build_csv([payload] * 11),
        )


def test_service_upload_limit(
    payload: dict[str, Any],
) -> None:
    """Enforce configured byte limits during CSV parsing."""

    content = build_csv([payload])

    service = CSVPredictionService(
        BatchSettings(
            max_rows=10,
            max_upload_bytes=len(content) - 1,
        )
    )

    with pytest.raises(
        CSVLimitError,
        match="upload size limit",
    ):
        service.parse(
            "customers.csv",
            content,
        )


def test_service_exact_upload_limit(
    payload: dict[str, Any],
) -> None:
    """Accept a file exactly at its configured byte limit."""

    content = build_csv([payload])

    service = CSVPredictionService(
        BatchSettings(
            max_rows=10,
            max_upload_bytes=len(content),
        )
    )

    requests = service.parse(
        "customers.csv",
        content,
    )

    assert len(requests) == 1


def test_sensitive_values_not_exposed(
    service: CSVPredictionService,
    payload: dict[str, Any],
) -> None:
    """Prevent raw invalid values from appearing in errors."""

    payload["monetary_total"] = "private_invalid_value"

    with pytest.raises(CSVValidationError) as captured:

        service.parse(
            "customers.csv",
            build_csv([payload]),
        )

    assert (
        "private_invalid_value"
        not in str(captured.value)
    )