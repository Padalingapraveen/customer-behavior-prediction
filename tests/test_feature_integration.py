"""Day 5 regression, leakage and integration checks."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import pipeline
from src.features.advanced_features import (
    build_advanced_features, engagement_score, price_proxy, validate_advanced_features,
)
from src.features.customer_features import build_customer_features
from src.features.targets import build_targets
from src.utils.config import load_config


@pytest.fixture
def settings():
    return deepcopy(load_config()['features'])


@pytest.fixture
def transactions():
    return pd.DataFrame({
        'customer_id': [1, 1, 1, 2, 1, 2],
        'invoice': ['A', 'A', 'B', 'C', 'D', 'E'],
        'invoice_date': pd.to_datetime(['2011-01-01', '2011-01-01', '2011-04-01', '2011-05-01', '2011-09-01', '2011-11-30']),
        'stock_code': ['M', 'B', 'M', 'M', 'M', 'B'],
        'description': ['MUG', 'BAG', 'MUG', 'MUG', 'MUG', 'BAG'],
        'quantity': [1, 1, 1, 1, 1, 1],
        'price': [10., 20., 10., 10., 8., 20.],
        'transaction_value': [10., 20., 10., 10., 8., 20.],
        'transaction_type': ['purchase'] * 6,
    })


@pytest.fixture
def advanced(transactions, settings):
    base = build_customer_features(transactions, settings['prediction_date'])
    return build_advanced_features(base, transactions, transactions, settings['prediction_date'], settings)


def test_complete_matrix(advanced, settings):
    validate_advanced_features(advanced, settings)
    assert advanced.shape == (2, 22)
    a = advanced.set_index('customer_id')
    assert a.loc[1, 'seasonal_concentration'] == pytest.approx(.5)
    assert a.loc[2, 'seasonal_concentration'] == 1
    assert a.loc[1, 'affinity_kitchen_dining'] == pytest.approx(.5)
    assert a.loc[1, 'affinity_bags_accessories'] == pytest.approx(.5)
    assert a.loc[1, 'affinity_toys_games'] == 0
    assert a['discount_sensitivity'].eq(0).all()


def test_future_invariance(transactions, settings, advanced):
    cutoff = settings['prediction_date']
    changed = transactions.copy()
    changed.loc[changed.invoice_date.ge(cutoff), ['price', 'transaction_value']] = 9999.
    base = build_customer_features(changed, cutoff)
    actual = build_advanced_features(base, changed, changed, cutoff, settings)
    pd.testing.assert_frame_equal(actual, advanced)


@pytest.mark.parametrize('column,value', [('seasonal_concentration', .1), ('discount_sensitivity', 1.1), ('engagement_score', -1), ('affinity_other', -1), ('affinity_other', .5), ('engagement_score', np.inf)])
def test_invalid_advanced(advanced, settings, column, value):
    advanced.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_advanced_features(advanced, settings)


def test_invalid_quarters(transactions, settings):
    base = build_customer_features(transactions, settings['prediction_date'])
    settings['seasonality']['periods_per_year'] = 12
    with pytest.raises(ValueError):
        build_advanced_features(base, transactions, transactions, settings['prediction_date'], settings)


def test_price_isolated_skus(transactions):
    result = price_proxy(transactions, 3)
    assert result.loc[result.stock_code.eq('B'), 'reference'].isna().all()
    assert result.loc[result.invoice.eq('D'), 'reduction'].iloc[0] == pytest.approx(.2)
    with pytest.raises(ValueError):
        price_proxy(transactions, 0)


def test_engagement_invalid_reference(advanced, settings):
    with pytest.raises(ValueError):
        engagement_score(advanced, advanced.iloc[:0], settings['engagement'])
    settings['engagement']['recency_weight'] = -1
    with pytest.raises(ValueError):
        engagement_score(advanced, advanced, settings['engagement'])


def test_target_alignment(transactions, settings):
    cutoff = settings['prediction_date']
    base = build_customer_features(transactions, cutoff)
    targets = build_targets(base, transactions, cutoff, settings)
    assert targets.churn_label.tolist() == [0, 1]
    assert targets.future_clv.tolist() == [8., 0.]
    assert targets.next_purchase_days.iloc[0] == 0
    assert targets.next_purchase_days.isna().eq(targets.churn_label.eq(1)).all()
    assert targets.next_purchase_category.isna().eq(targets.churn_label.eq(1)).all()


def test_pipeline_csv(monkeypatch, tmp_path: Path, transactions):
    config = deepcopy(load_config())
    monkeypatch.setattr(pipeline, 'load_config', lambda: config)
    monkeypatch.setattr(pipeline, 'get_project_path', lambda _: tmp_path)
    monkeypatch.setattr(pipeline, 'load_interim_dataset', lambda _: transactions.copy())
    pipeline.run_pipeline()
    for key, width in [('customer_features', 11), ('advanced_customer_features', 22), ('customer_targets', 6)]:
        frame = pd.read_csv(tmp_path / config['features']['output'][key])
        assert frame.shape == (2, width)


def test_pipeline_failure(monkeypatch):
    def fail(_):
        raise RuntimeError('Synthetic loader failure')
    monkeypatch.setattr(pipeline, 'load_interim_dataset', fail)
    with pytest.raises(RuntimeError, match='Synthetic loader failure'):
        pipeline.run_pipeline()
