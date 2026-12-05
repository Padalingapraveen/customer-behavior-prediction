"""Advanced feature and temporal price tests."""
import pandas as pd
import pytest

from src.features.advanced_features import engagement_score, price_proxy
from src.features.product_categories import classify_products
from src.utils.config import load_config


def test_categories() -> None:
    settings = load_config()['features']['categories']
    assert classify_products(pd.Series(['CHRISTMAS MUG', 'CAKESTAND', 'BAGS', 'CUPBOARD', None]), settings).tolist() == ['seasonal', 'kitchen_dining', 'bags_accessories', 'other', 'other']


def test_price_strict_timestamp() -> None:
    p = pd.DataFrame({'stock_code': ['A'] * 5, 'invoice_date': pd.to_datetime(['2011-01-01', '2011-01-02', '2011-01-03', '2011-01-04', '2011-01-04']), 'price': [10., 10., 10., 8., 6.]})
    result = price_proxy(p, 3)
    assert result['reference'].iloc[:3].isna().all()
    assert result['reduction'].iloc[3:].tolist() == pytest.approx([.2, .4])
    pd.testing.assert_frame_equal(result.iloc[:4].reset_index(drop=True), price_proxy(p.iloc[:4], 3))


def test_engagement_reference() -> None:
    base = pd.DataFrame({'recency_days': [1, 10], 'frequency': [10, 1], 'monetary_total': [100, 10]})
    weights = load_config()['features']['engagement']
    assert engagement_score(base, base, weights).tolist() == pytest.approx([75, 25])
