"""Deterministic description-based product categories."""
import re
from typing import Any

import pandas as pd


def category_names(settings: dict[str, Any]) -> list[str]:
    """Return configured categories in deterministic order."""
    return [*settings['priority'], settings['fallback']]


def classify_products(descriptions: pd.Series, settings: dict[str, Any]) -> pd.Series:
    """Classify descriptions using first matching keyword group."""
    normalized = descriptions.fillna('').astype(str).str.upper()
    result = pd.Series(settings['fallback'], index=descriptions.index, dtype='string')
    for category in settings['priority']:
        words = settings['keywords'][category]
        patterns = [re.escape(word.upper()).replace(r'\ ', r'\s+') + r'S?' for word in words]
        pattern = r'\b(?:' + '|'.join(patterns) + r')\b'
        mask = result.eq(settings['fallback']) & normalized.str.contains(pattern, regex=True)
        result.loc[mask] = category
    return result
