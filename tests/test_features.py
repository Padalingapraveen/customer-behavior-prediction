"""Tests for point-in-time customer feature calculations."""
import numpy as np
import pandas as pd
import pytest

from src.features.customer_features import build_customer_features, gap_variance, purchase_trend
from src.features.pipeline import validate_features
from src.features.temporal import historical_transactions, prediction_timestamp

CUTOFF = '2011-09-01'


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Create historical purchases, a return and a future purchase."""
    return pd.DataFrame({
        'customer_id': [1] * 5,
        'invoice': ['1001', '1002', '1003', 'C1004', '1005'],
        'invoice_date': pd.to_datetime(['2011-08-01', '2011-08-10', '2011-08-20', '2011-08-25', '2011-09-05']),
        'quantity': [5, 3, 4, -2, 6],
        'transaction_value': [50., 60., 60., -20., 60.],
        'transaction_type': ['purchase', 'purchase', 'purchase', 'return', 'purchase'],
    })


@pytest.mark.parametrize('column,expected', [
    ('recency_days', 12), ('frequency', 3), ('monetary_total', 170),
    ('monetary_average', 170 / 3), ('historical_clv', 150),
    ('average_basket_size', 4), ('return_rate', 2 / 12),
    ('purchase_gap_variance', .25), ('purchase_frequency_trend', 0),
])
def test_feature_values(transactions: pd.DataFrame, column: str, expected: float) -> None:
    assert build_customer_features(transactions, CUTOFF).iloc[0][column] == pytest.approx(expected)


def test_future_invariance(transactions: pd.DataFrame) -> None:
    expected = build_customer_features(transactions.iloc[:4], CUTOFF)
    pd.testing.assert_frame_equal(expected, build_customer_features(transactions, CUTOFF))


def test_exact_cutoff(transactions: pd.DataFrame) -> None:
    transactions.loc[4, 'invoice_date'] = pd.Timestamp(CUTOFF)
    assert len(historical_transactions(transactions, CUTOFF)) == 4


def test_future_customer(transactions: pd.DataFrame) -> None:
    transactions.loc[4, 'customer_id'] = 2
    assert build_customer_features(transactions, CUTOFF)['customer_id'].tolist() == [1]


def test_distinct_invoice(transactions: pd.DataFrame) -> None:
    extra = transactions.iloc[[0]].copy()
    result = build_customer_features(pd.concat([transactions, extra]), CUTOFF).iloc[0]
    assert result['frequency'] == 3
    assert result['monetary_total'] == 220


def test_no_purchase(transactions: pd.DataFrame) -> None:
    assert build_customer_features(transactions.iloc[[3, 4]], CUTOFF).empty


def test_single_order(transactions: pd.DataFrame) -> None:
    result = build_customer_features(transactions.iloc[[0]], CUTOFF).iloc[0]
    assert result['purchase_gap_variance'] == 0
    assert result['return_rate'] == 0


def test_inactive_month() -> None:
    dates = pd.Series(pd.to_datetime(['2011-06-01', '2011-06-02']))
    assert purchase_trend(dates, pd.Timestamp(CUTOFF), 'M', 0) == pytest.approx(-1)


def test_gap_default() -> None:
    assert gap_variance(pd.Series(pd.to_datetime(['2011-08-01'])), 0) == 0


@pytest.mark.parametrize('value', ['NaT', '2011-09-01T00:00:00Z'])
def test_invalid_cutoff(value: str) -> None:
    with pytest.raises(ValueError):
        prediction_timestamp(value)


def test_validation(transactions: pd.DataFrame) -> None:
    validate_features(build_customer_features(transactions, CUTOFF))


@pytest.mark.parametrize('problem', ['empty', 'missing', 'duplicate', 'infinite', 'negative', 'inconsistent'])
def test_invalid_matrix(transactions: pd.DataFrame, problem: str) -> None:
    result = build_customer_features(transactions, CUTOFF)
    if problem == 'empty':
        result = result.iloc[:0]
    elif problem == 'missing':
        result.loc[0, 'return_rate'] = np.nan
    elif problem == 'duplicate':
        result = pd.concat([result, result])
    elif problem == 'infinite':
        result.loc[0, 'return_rate'] = np.inf
    elif problem == 'negative':
        result.loc[0, 'return_rate'] = -1
    else:
        result.loc[0, 'monetary_average'] = 1
    with pytest.raises(ValueError):
        validate_features(result)
