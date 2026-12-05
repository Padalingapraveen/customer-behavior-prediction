"""Calculate historical customer features without future information."""
import numpy as np
import pandas as pd

from src.features.temporal import historical_transactions, prediction_timestamp
from src.utils.config import load_config

FEATURE_COLUMNS = [
    'recency_days', 'frequency', 'monetary_total', 'monetary_average',
    'historical_clv', 'average_basket_size', 'purchase_frequency_trend',
    'purchase_gap_variance', 'return_rate',
]


def purchase_trend(dates: pd.Series, cutoff: pd.Timestamp, period: str, default: float) -> float:
    """Calculate order-count slope across months including inactive months."""
    months = dates.dt.to_period(period)
    end = (cutoff - pd.Timedelta(nanoseconds=1)).to_period(period)
    index = pd.period_range(months.min(), end, freq=period)
    counts = months.value_counts().reindex(index, fill_value=0).to_numpy(dtype=float)
    if len(counts) < 2:
        return default
    x = np.arange(len(counts), dtype=float)
    return float(np.polyfit(x, counts, 1)[0])


def gap_variance(dates: pd.Series, default: float) -> float:
    """Calculate population variance of consecutive order gaps in days."""
    gaps = dates.sort_values().diff().dropna().dt.total_seconds() / 86400
    return float(gaps.var(ddof=0)) if len(gaps) else default


def build_customer_features(df: pd.DataFrame, prediction_date: str | pd.Timestamp) -> pd.DataFrame:
    """Build one row per eligible historical purchasing customer."""
    settings = load_config()['features']
    cutoff = prediction_timestamp(prediction_date)
    history = historical_transactions(df, cutoff)
    history = history.loc[history['customer_id'].notna()]
    purchases = history.loc[history['transaction_type'].eq('purchase')]
    returns = history.loc[history['transaction_type'].eq('return')]
    minimum = int(settings['minimum_purchase_orders'])
    if minimum < 1:
        raise ValueError('Minimum purchase orders must be positive.')
    orders = purchases.groupby(['customer_id', 'invoice'], as_index=False).agg(
        order_date=('invoice_date', 'min'),
        spending=('transaction_value', 'sum'), units=('quantity', 'sum'),
    )
    returned = returns.groupby('customer_id').agg(
        value=('transaction_value', 'sum'), units=('quantity', 'sum'),
    ).abs()
    records = []
    for customer, group in orders.groupby('customer_id', sort=True):
        frequency = len(group)
        if frequency < minimum:
            continue
        dates = group['order_date']
        spending = float(group['spending'].sum())
        units = float(group['units'].sum())
        return_value = float(returned.loc[customer, 'value']) if customer in returned.index else 0.0
        return_units = float(returned.loc[customer, 'units']) if customer in returned.index else 0.0
        records.append({
            'customer_id': int(customer), 'prediction_date': cutoff,
            'recency_days': (cutoff.normalize() - dates.max().normalize()).days,
            'frequency': frequency, 'monetary_total': spending,
            'monetary_average': spending / frequency,
            'historical_clv': spending - return_value,
            'average_basket_size': units / frequency,
            'purchase_frequency_trend': purchase_trend(
                dates, cutoff, settings['trend']['period'],
                float(settings['defaults']['purchase_frequency_trend']),
            ),
            'purchase_gap_variance': gap_variance(
                dates, float(settings['defaults']['purchase_gap_variance']),
            ),
            'return_rate': return_units / units,
        })
    return pd.DataFrame(records, columns=['customer_id', 'prediction_date', *FEATURE_COLUMNS])
