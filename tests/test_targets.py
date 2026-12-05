"""Tests for target boundaries and censoring."""
import pandas as pd
import pytest

from src.features.targets import build_targets
from src.utils.config import load_config


def test_target_window() -> None:
    cutoff = pd.Timestamp('2011-09-01')
    base = pd.DataFrame({'customer_id': [1, 2], 'prediction_date': [cutoff] * 2})
    data = pd.DataFrame({'customer_id': [1, 1, 2], 'invoice': ['A', 'B', 'C'], 'invoice_date': pd.to_datetime(['2011-09-01', '2011-09-02', '2011-11-30']), 'transaction_type': ['purchase', 'return', 'purchase'], 'transaction_value': [10., -2., 20.], 'description': ['MUG', 'MUG', 'BAG']})
    settings = load_config()['features']
    result = build_targets(base, data, cutoff, settings)
    assert result['churn_label'].tolist() == [0, 1]
    assert result['future_clv'].tolist() == [8., 0.]
    assert result['next_purchase_category'].iloc[0] == 'kitchen_dining'
    assert pd.isna(result['next_purchase_days'].iloc[1])
    with pytest.raises(ValueError, match='Incomplete'):
        build_targets(base, data, cutoff, {**settings, 'observation_end_exclusive': '2011-10-01'})
