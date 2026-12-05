"""Future outcomes kept separate from historical predictors."""
from typing import Any

import pandas as pd

from src.features.product_categories import classify_products
from src.features.temporal import prediction_timestamp


def build_targets(base: pd.DataFrame, transactions: pd.DataFrame, cutoff: str | pd.Timestamp,
                  settings: dict[str, Any]) -> pd.DataFrame:
    """Build fully observed half-open future-window labels for eligible customers."""
    start = prediction_timestamp(cutoff)
    churn_days = int(settings['churn_window_days'])
    clv_days = int(settings['clv_window_days'])
    if min(churn_days, clv_days) < 1:
        raise ValueError('Target windows must be positive.')
    end = start + pd.Timedelta(days=churn_days)
    clv_end = start + pd.Timedelta(days=clv_days)
    if max(end, clv_end) > prediction_timestamp(settings['observation_end_exclusive']):
        raise ValueError('Incomplete future observation window.')
    if not base['prediction_date'].eq(start).all() or base['customer_id'].duplicated().any():
        raise ValueError('Invalid target snapshot keys.')
    future = transactions.loc[transactions['invoice_date'].ge(start) & transactions['customer_id'].isin(base['customer_id'])]
    purchases = future.loc[future['invoice_date'].lt(end) & future['transaction_type'].eq('purchase')].copy()
    net = future.loc[future['invoice_date'].lt(clv_end) & future['transaction_type'].isin(['purchase', 'return'])].groupby('customer_id')['transaction_value'].sum()
    first = purchases.groupby(['customer_id', 'invoice'])['invoice_date'].min().reset_index().sort_values(['invoice_date', 'invoice']).drop_duplicates('customer_id')
    lines = purchases.merge(first[['customer_id', 'invoice']], on=['customer_id', 'invoice'])
    lines['category'] = classify_products(lines['description'], settings['categories'])
    dominant = lines.groupby(['customer_id', 'category'])['transaction_value'].sum().reset_index().sort_values(['transaction_value', 'category'], ascending=[False, True]).drop_duplicates('customer_id').set_index('customer_id')['category']
    result = base[['customer_id', 'prediction_date']].copy()
    result['churn_label'] = (~result['customer_id'].isin(first['customer_id'])).astype(int)
    result['future_clv'] = result['customer_id'].map(net).fillna(0.0)
    result['next_purchase_days'] = (result['customer_id'].map(first.set_index('customer_id')['invoice_date']) - start).dt.total_seconds() / 86400
    result['next_purchase_category'] = result['customer_id'].map(dominant)
    return result
