"""Generate and persist validated historical customer features."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.interim_loader import load_interim_dataset
from src.features.advanced_features import build_advanced_features, validate_advanced_features
from src.features.targets import build_targets
from src.features.customer_features import FEATURE_COLUMNS, build_customer_features
from src.utils.config import get_project_path, load_config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


def validate_features(df: pd.DataFrame) -> None:
    """Reject empty, incomplete or inconsistent feature matrices."""
    required = ['customer_id', 'prediction_date', *FEATURE_COLUMNS]
    if df.empty or not set(required).issubset(df.columns):
        raise ValueError('Empty or incomplete feature matrix.')
    if df[required].isna().any().any():
        raise ValueError('Missing feature values.')
    if df.duplicated(['customer_id', 'prediction_date']).any():
        raise ValueError('Duplicate customer snapshots.')
    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite feature values.')
    nonnegative = ['recency_days', 'monetary_total', 'monetary_average',
                   'average_basket_size', 'purchase_gap_variance', 'return_rate']
    if df[nonnegative].lt(0).any().any() or df['frequency'].lt(1).any():
        raise ValueError('Invalid feature ranges.')
    if not np.allclose(df['monetary_average'] * df['frequency'], df['monetary_total']):
        raise ValueError('Inconsistent monetary features.')


def save_features(df: pd.DataFrame) -> Path:
    """Validate and save the configured feature CSV."""
    validate_features(df)
    config = load_config()
    path = get_project_path(config['paths']['processed_data']) / config['features']['output']['customer_features']
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run_pipeline() -> None:
    """Execute the Day 4 feature generation workflow."""
    configure_logging()
    try:
        cutoff = load_config()['features']['prediction_date']
        logger.info('Building historical features | cutoff=%s', cutoff)
        data = load_interim_dataset('customer_transactions')
        features = build_customer_features(data, cutoff)
        path = save_features(features)
        config = load_config()
        settings = config['features']
        products = load_interim_dataset('product_transactions')
        advanced = build_advanced_features(features, data, products, cutoff, settings)
        validate_features(advanced)
        validate_advanced_features(advanced, settings)
        targets = build_targets(features, data, cutoff, settings)
        for frame, key in [(advanced, 'advanced_customer_features'), (targets, 'customer_targets')]:
            destination = path.parent / settings['output'][key]
            frame.to_csv(destination, index=False)
            logger.info('Saved %s | rows=%d | columns=%d', destination, len(frame), len(frame.columns))
        logger.info('Features saved | customers=%d | columns=%d | path=%s', len(features), len(features.columns), path)
    except Exception:
        logger.exception('Feature generation failed')
        raise


if __name__ == '__main__':
    run_pipeline()
