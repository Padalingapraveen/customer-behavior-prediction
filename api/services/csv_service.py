"""Parse and validate CSV files for customer batch predictions."""

import csv
import logging
import re
from io import StringIO

from pydantic import ValidationError

from api.schemas.prediction import (
    MODEL_FEATURE_COLUMNS,
    PredictionRequest,
)
from api.settings import BatchSettings


logger = logging.getLogger(__name__)


REQUIRED_CSV_COLUMNS = (
    "customer_id",
    "prediction_date",
    *MODEL_FEATURE_COLUMNS,
)

INTEGER_COLUMNS = frozenset(
    {
        "customer_id",
        "recency_days",
        "frequency",
    }
)

STRING_COLUMNS = frozenset(
    {
        "prediction_date",
        "country",
    }
)

FLOAT_COLUMNS = frozenset(
    set(REQUIRED_CSV_COLUMNS)
    - INTEGER_COLUMNS
    - STRING_COLUMNS
)

INTEGER_PATTERN = re.compile(
    r"[+-]?[0-9]+"
)

FLOAT_PATTERN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)


class CSVValidationError(ValueError):
    """Represent an invalid CSV prediction upload."""


class CSVLimitError(CSVValidationError):
    """Represent a CSV upload exceeding configured limits."""


def validate_filename(filename: str) -> str:
    """Validate and return a safe CSV filename."""

    if not isinstance(filename, str):
        raise CSVValidationError(
            "A CSV filename is required"
        )

    filename = filename.strip()

    if not filename:
        raise CSVValidationError(
            "A CSV filename is required"
        )

    if (
        "/" in filename
        or "\\" in filename
        or any(ord(char) < 32 for char in filename)
        or "\x7f" in filename
    ):
        raise CSVValidationError(
            "Invalid CSV filename"
        )

    if (
        not filename.lower().endswith(".csv")
        or not filename[:-4].strip()
    ):
        raise CSVValidationError(
            "Only CSV files are supported"
        )

    return filename


def decode_csv(
    content: bytes,
    max_upload_bytes: int,
) -> str:
    """Validate upload size and decode UTF-8 CSV content."""

    if not isinstance(content, bytes):
        raise CSVValidationError(
            "CSV content must be bytes"
        )

    if not content:
        raise CSVValidationError(
            "CSV file is empty"
        )

    if len(content) > max_upload_bytes:
        raise CSVLimitError(
            "CSV file exceeds the configured upload size limit"
        )

    try:
        decoded = content.decode("utf-8-sig")

    except UnicodeDecodeError:
        raise CSVValidationError(
            "CSV file must use UTF-8 encoding"
        ) from None

    if not decoded.strip():
        raise CSVValidationError(
            "CSV file is empty"
        )

    if "\x00" in decoded:
        raise CSVValidationError(
            "CSV file contains invalid null characters"
        )

    return decoded


def validate_headers(
    headers: list[str],
) -> None:
    """Verify that CSV headers match the prediction contract."""

    if not headers:
        raise CSVValidationError(
            "CSV header is missing"
        )

    if any(not header.strip() for header in headers):
        raise CSVValidationError(
            "CSV contains empty column names"
        )

    if len(headers) != len(set(headers)):
        raise CSVValidationError(
            "CSV contains duplicate column names"
        )

    expected = set(REQUIRED_CSV_COLUMNS)
    received = set(headers)

    missing = expected - received
    unexpected = received - expected

    if missing:
        raise CSVValidationError(
            "Missing required CSV columns: "
            + ", ".join(sorted(missing))
        )

    if unexpected:
        raise CSVValidationError(
            "CSV contains unexpected columns"
        )


def convert_csv_value(
    column: str,
    value: str,
    row_number: int,
) -> int | float | str:
    """Convert a CSV string into its required Python type."""

    value = value.strip()

    if not value:
        raise CSVValidationError(
            f"Row {row_number}: missing value for {column}"
        )

    if column in STRING_COLUMNS:
        return value

    if column in INTEGER_COLUMNS:

        if INTEGER_PATTERN.fullmatch(value) is None:
            raise CSVValidationError(
                f"Row {row_number}: "
                f"{column} must be an integer"
            )

        try:
            return int(value)

        except ValueError:
            raise CSVValidationError(
                f"Row {row_number}: "
                f"{column} contains an invalid integer"
            ) from None

    if column in FLOAT_COLUMNS:

        if FLOAT_PATTERN.fullmatch(value) is None:
            raise CSVValidationError(
                f"Row {row_number}: "
                f"{column} must be numerical"
            )

        return float(value)

    raise CSVValidationError(
        "Unexpected CSV column"
    )


def validate_csv_row(
    headers: list[str],
    values: list[str],
    row_number: int,
) -> PredictionRequest:
    """Convert and validate one complete CSV customer record."""

    if len(values) != len(headers):
        raise CSVValidationError(
            f"Row {row_number}: incorrect number of columns"
        )

    converted = {
        column: convert_csv_value(
            column,
            value,
            row_number,
        )
        for column, value in zip(headers, values)
    }

    try:
        return PredictionRequest.model_validate(
            converted
        )

    except ValidationError as exc:

        error = exc.errors(
            include_input=False,
            include_context=False,
            include_url=False,
        )[0]

        field = ".".join(
            str(part)
            for part in error["loc"]
        )

        raise CSVValidationError(
            f"Row {row_number}: "
            f"invalid value for {field}"
        ) from None


class CSVPredictionService:
    """Validate CSV uploads before model inference."""

    def __init__(
        self,
        settings: BatchSettings,
    ) -> None:
        """Initialize CSV processing with validated limits."""

        self._settings = settings

    def parse(
        self,
        filename: str,
        content: bytes,
    ) -> list[PredictionRequest]:
        """Return an ordered batch of validated prediction requests."""

        validate_filename(filename)

        decoded = decode_csv(
            content,
            self._settings.max_upload_bytes,
        )

        logger.info(
            "CSV validation started: bytes=%d",
            len(content),
        )

        reader = csv.reader(
            StringIO(decoded, newline=""),
            strict=True,
        )

        requests: list[PredictionRequest] = []

        try:

            headers = next(reader, None)

            if headers is None:
                raise CSVValidationError(
                    "CSV header is missing"
                )

            validate_headers(headers)

            while True:

                row_number = reader.line_num + 1

                values = next(reader, None)

                if values is None:
                    break

                if len(requests) >= self._settings.max_rows:
                    raise CSVLimitError(
                        "CSV exceeds the configured row limit"
                    )

                request = validate_csv_row(
                    headers,
                    values,
                    row_number,
                )

                requests.append(request)

        except csv.Error:

            logger.warning(
                "Malformed CSV structure rejected"
            )

            raise CSVValidationError(
                "CSV file contains malformed records"
            ) from None

        if not requests:
            raise CSVValidationError(
                "CSV file contains no customer records"
            )

        logger.info(
            "CSV validation completed: records=%d",
            len(requests),
        )

        return requests