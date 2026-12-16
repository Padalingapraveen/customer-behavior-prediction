"""Isolated HTTP contract tests for the batch prediction client."""

import csv
from io import StringIO
from unittest.mock import Mock

import httpx
import pytest

from api.services.csv_service import REQUIRED_CSV_COLUMNS, CSVValidationError
from frontend.batch_client import (
    BatchClientError,
    batch_results_frame,
    submit_batch,
    summarize_batch,
)


@pytest.fixture
def api_config():
    """Provide a small valid backend configuration."""
    return {
        "host": "127.0.0.1", "port": 8000,
        "performance_targets": {"p95_latency_ms": 400},
        "batch": {"max_rows": 2, "max_upload_bytes": 4096},
    }


@pytest.fixture
def content():
    """Provide two valid records with the same customer identity."""
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=REQUIRED_CSV_COLUMNS)
    writer.writeheader()
    row = dict.fromkeys(REQUIRED_CSV_COLUMNS, 0)
    row.update(customer_id=14096, prediction_date="2011-09-01",
               frequency=1, country="United Kingdom")
    writer.writerow(row)
    writer.writerow(row)
    return stream.getvalue().encode()


@pytest.fixture
def payload():
    """Return a valid persisted response containing repeated customer IDs."""
    prediction = {
        "prediction_id": 1, "customer_id": 14096,
        "prediction_date": "2011-09-01", "prediction_horizon_days": 90,
        "churn_probability": 0.6, "churn_threshold": 0.5, "churn_class": 1,
        "predicted_clv": 100.0, "churn_model_name": "lightgbm",
        "churn_experiment_id": "test-churn", "clv_model_name": "clv_regression",
        "clv_experiment_id": "test-clv",
    }
    second = dict(prediction, prediction_id=2, churn_probability=0.2,
                  churn_class=0, predicted_clv=-20.0)
    return {"filename": "customers.csv", "total_records": 2,
            "successful_predictions": 2, "predictions": [prediction, second]}


def test_success(api_config, content, payload):
    """Verify multipart upload, response reconciliation and signed CLV."""
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/predict/batch"
        assert "multipart/form-data" in request.headers["content-type"]
        assert b'name="file"' in request.content
        assert content in request.content
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://test", transport=transport) as client:
        result = submit_batch("customers.csv", content, api_config, client=client)
    assert batch_results_frame(result)["prediction_id"].tolist() == [1, 2]
    assert summarize_batch(result) == {
        "total_records": 2, "unique_customers": 1,
        "predicted_churn_records": 1, "predicted_non_churn_records": 1,
        "churn_rate": 0.5, "total_predicted_clv": 80.0,
    }


@pytest.mark.parametrize("filename,data", [
    ("bad.exe", b"x"), ("../bad.csv", b"x"), ("a.csv", b""),
    ("a.csv", b"\xff"), ("a.csv", b"customer_id\n1"),
    ("a.csv", b"x" * 4097),
])
def test_invalid_upload(api_config, filename, data):
    """Reject invalid input before any HTTP request."""
    client = Mock()
    with pytest.raises(CSVValidationError):
        submit_batch(filename, data, api_config, client=client)
    client.post.assert_not_called()


@pytest.mark.parametrize("status,uncertain", [(413, False), (422, False),
                                               (500, True), (503, True),
                                               (302, True)])
def test_http_failure(api_config, content, status, uncertain):
    """Never retry rejected or unexpected HTTP responses."""
    client = Mock()
    client.post.return_value = httpx.Response(status)
    with pytest.raises(BatchClientError) as error:
        submit_batch("customers.csv", content, api_config, client=client)
    assert error.value.outcome_uncertain is uncertain
    client.post.assert_called_once()


def test_timeout(api_config, content):
    """A timeout may occur after a successful database commit."""
    client = Mock()
    client.post.side_effect = httpx.ReadTimeout("timeout")
    with pytest.raises(BatchClientError) as error:
        submit_batch("customers.csv", content, api_config, client=client)
    assert error.value.outcome_uncertain
    client.post.assert_called_once()


@pytest.mark.parametrize("field,value", [("filename", "other.csv"),
                                         ("total_records", 3),
                                         ("successful_predictions", 1)])
def test_invalid_response(api_config, content, payload, field, value):
    """Reject mismatched or internally inconsistent responses."""
    payload[field] = value
    client = Mock()
    client.post.return_value = httpx.Response(200, json=payload)
    with pytest.raises(BatchClientError) as error:
        submit_batch("customers.csv", content, api_config, client=client)
    assert error.value.outcome_uncertain
    client.post.assert_called_once()


def test_wrong_customer(api_config, content, payload):
    """Reject predictions for a customer absent from the submitted row."""
    payload["predictions"][1]["customer_id"] = 12348
    client = Mock()
    client.post.return_value = httpx.Response(200, json=payload)
    with pytest.raises(BatchClientError, match="does not match"):
        submit_batch("customers.csv", content, api_config, client=client)


def test_row_limit(api_config, content):
    """Reject a valid CSV exceeding the configured row count."""
    api_config["batch"]["max_rows"] = 1
    client = Mock()
    with pytest.raises(CSVValidationError, match="row limit"):
        submit_batch("customers.csv", content, api_config, client=client)
    client.post.assert_not_called()
