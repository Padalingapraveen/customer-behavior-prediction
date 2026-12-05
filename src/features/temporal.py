"""Point-in-time transaction selection."""
import pandas as pd


def prediction_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """Parse a finite, timezone-naive prediction timestamp."""
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tz is not None:
        raise ValueError("Prediction date must be valid and timezone-naive.")
    return timestamp


def historical_transactions(df: pd.DataFrame, prediction_date: str | pd.Timestamp) -> pd.DataFrame:
    """Return only transactions strictly before the cutoff."""
    cutoff = prediction_timestamp(prediction_date)
    dates = df['invoice_date']
    if not pd.api.types.is_datetime64_any_dtype(dates) or dates.isna().any():
        raise ValueError('Valid datetime transaction dates are required.')
    if dates.dt.tz is not None:
        raise ValueError('Transaction dates must be timezone-naive.')
    return df.loc[dates.lt(cutoff)].copy()
