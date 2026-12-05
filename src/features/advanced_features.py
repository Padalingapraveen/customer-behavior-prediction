"""Historical seasonality, affinity, price proxy and engagement."""
from typing import Any

import numpy as np
import pandas as pd

from src.features.product_categories import category_names, classify_products
from src.features.temporal import historical_transactions


def engagement_score(features: pd.DataFrame, reference: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Score RFM against an explicit reference cohort using midrank percentiles."""
    columns = ['recency_days', 'frequency', 'monetary_total']
    keys = ['recency_weight', 'frequency_weight', 'monetary_weight']
    w = np.array([weights[k] for k in keys])
    if reference.empty or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError('Invalid engagement reference or weights.')
    score = np.zeros(len(features))
    for column, weight in zip(columns, w):
        sign = -1 if column == 'recency_days' else 1
        values = np.sort(reference[column].to_numpy(dtype=float) * sign)
        query = features[column].to_numpy(dtype=float) * sign
        ranks = (np.searchsorted(values, query, 'left') + np.searchsorted(values, query, 'right')) / (2 * len(values))
        score += weight * ranks
    return pd.Series(100 * score, index=features.index)


def price_proxy(products: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """Compare prices with expanding median of strictly earlier SKU observations."""
    if minimum < 1:
        raise ValueError('Minimum reference observations must be positive.')
    p = products.sort_values(['stock_code', 'invoice_date'], kind='stable').copy().reset_index(drop=True)
    # At each timestamp use the median available before its first row.
    medians = p.groupby('stock_code', sort=False)['price'].expanding(min_periods=minimum).median().reset_index(level=0, drop=True)
    p['reference'] = medians.groupby(p['stock_code']).shift()
    first = ~p.duplicated(['stock_code', 'invoice_date'])
    references = p.loc[first, ['stock_code', 'invoice_date', 'reference']]
    p = p.drop(columns='reference').merge(references, on=['stock_code', 'invoice_date'], validate='many_to_one')
    p['reduction'] = (1 - p['price'] / p['reference']).clip(0, 1)
    return p


def build_advanced_features(base: pd.DataFrame, customers: pd.DataFrame, products: pd.DataFrame,
                            cutoff: str | pd.Timestamp, settings: dict[str, Any]) -> pd.DataFrame:
    """Extend eligible historical snapshots without using future transactions."""
    if settings['seasonality']['periods_per_year'] != 4:
        raise ValueError('Quarterly seasonality requires four periods.')
    p = historical_transactions(customers, cutoff)
    p = p.loc[p['transaction_type'].eq('purchase') & p['customer_id'].isin(base['customer_id'])].copy()
    orders = p.groupby(['customer_id', 'invoice'])['invoice_date'].min().reset_index()
    quarters = orders.groupby(['customer_id', orders['invoice_date'].dt.quarter]).size().unstack(fill_value=0)
    concentration = quarters.div(quarters.sum(axis=1), axis=0).pow(2).sum(axis=1)
    categories = settings['categories']
    p['category'] = classify_products(p['description'], categories)
    spending = p.groupby(['customer_id', 'category'])['transaction_value'].sum().unstack(fill_value=0)
    spending = spending.reindex(columns=category_names(categories), fill_value=0)
    affinity = spending.div(spending.sum(axis=1), axis=0).add_prefix('affinity_')
    catalog = historical_transactions(products, cutoff)
    catalog = catalog.loc[catalog['transaction_type'].eq('purchase')]
    priced = price_proxy(catalog, int(settings['discount']['minimum_reference_observations']))
    proxy = priced.dropna(subset=['reduction', 'customer_id']).groupby('customer_id')['reduction'].mean()
    result = base.copy()
    result['seasonal_concentration'] = result['customer_id'].map(concentration)
    result['discount_sensitivity'] = result['customer_id'].map(proxy).fillna(0.0)
    result['engagement_score'] = engagement_score(base, base, settings['engagement'])
    return result.merge(affinity, left_on='customer_id', right_index=True, how='left', validate='one_to_one')


def validate_advanced_features(df: pd.DataFrame, settings: dict[str, Any]) -> None:
    """Validate advanced feature ranges and affinity normalization."""
    affinity = ['affinity_' + name for name in category_names(settings['categories'])]
    columns = ['seasonal_concentration', 'discount_sensitivity', 'engagement_score', *affinity]
    if df.empty or not np.isfinite(df[columns].to_numpy(dtype=float)).all():
        raise ValueError('Invalid advanced feature values.')
    if not df['seasonal_concentration'].between(.25 - 1e-9, 1 + 1e-9).all():
        raise ValueError('Invalid seasonal concentration.')
    if not df['discount_sensitivity'].between(0, 1).all() or not df['engagement_score'].between(0, 100 + 1e-9).all():
        raise ValueError('Invalid advanced score.')
    if (df[affinity] < 0).any().any() or not np.allclose(df[affinity].sum(axis=1), 1):
        raise ValueError('Invalid affinity vector.')
