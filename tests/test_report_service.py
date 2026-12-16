"""Verify report generation without inference, network or database activity."""

import csv
import json
from io import StringIO

import pytest

from api.schemas.batch import BatchPredictionResponse
from frontend.report_service import build_batch_csv, build_batch_pdf


@pytest.fixture
def make_result():
    """Build a validated response with repeated customer IDs and signed CLV."""
    def make(count=2, model_name='lightgbm'):
        rows = [dict(
            prediction_id=i + 1, customer_id=14096, prediction_date='2011-09-01',
            prediction_horizon_days=90, churn_probability=0.6 if i % 2 == 0 else 0.2,
            churn_threshold=0.5, churn_class=int(i % 2 == 0),
            predicted_clv=100.0 if i % 2 == 0 else -20.0,
            churn_model_name=model_name, churn_experiment_id='test-churn',
            clv_model_name='clv_regression', clv_experiment_id='test-clv',
        ) for i in range(count)]
        return BatchPredictionResponse.model_validate_json(json.dumps(dict(
            filename='customers.csv', total_records=count,
            successful_predictions=count, predictions=rows,
        )))
    return make


def test_csv_roundtrip(make_result):
    """Preserve order, all fields, signed values and model provenance."""
    result = make_result()
    content = build_batch_csv(result)
    assert content.startswith(b'\xef\xbb\xbf')
    rows = list(csv.DictReader(StringIO(content.decode('utf-8-sig'))))
    assert len(rows) == 2
    assert list(rows[0]) == list(result.predictions[0].model_dump())
    for row, expected in zip(rows, result.predictions):
        assert row == {key: str(value) for key, value in expected.model_dump(mode='json').items()}


@pytest.mark.parametrize('value', ['=1+1', '+cmd', '-cmd', '@SUM(1)', '\ttext'])
def test_csv_formula_protection(make_result, value):
    """Escape formula-like response text but retain numeric signed CLV."""
    # Strict API string validation strips leading whitespace.
    result = make_result(model_name=value)
    rows = list(csv.DictReader(StringIO(build_batch_csv(result).decode('utf-8-sig'))))
    expected = value.strip()
    if expected.startswith(('=', '+', '-', '@')):
        expected = "'" + expected
    assert rows[0]['churn_model_name'] == expected
    assert rows[1]['predicted_clv'] == '-20.0'


@pytest.mark.parametrize('count,pages', [(1, 1), (24, 1), (25, 2), (49, 3)])
def test_pdf_pagination(make_result, count, pages):
    """Verify actual PDF page objects, including partial last pages."""
    import re

    result = make_result(count)
    before = result.model_dump_json()
    content = build_batch_pdf(result)
    assert content.startswith(b'%PDF-')
    assert content.rstrip().endswith(b'%%EOF')
    assert len(re.findall(rb'/Type\s*/Page\b', content)) == pages
    assert result.model_dump_json() == before
