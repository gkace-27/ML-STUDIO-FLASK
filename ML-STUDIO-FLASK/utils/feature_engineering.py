"""
Lightweight datetime feature engineering for AutoML Studio.

Detects datetime-like columns and expands each into a handful of useful
numeric parts, then drops the original column so it isn't treated as a
high-cardinality categorical feature.
"""

import pandas as pd


def engineer_datetime_features(df: pd.DataFrame, datetime_columns: list) -> tuple[pd.DataFrame, list]:
    """
    For each column in `datetime_columns`, add <col>_year, _month, _day,
    _dayofweek (and drop the original column). Returns the new DataFrame
    and the list of columns actually engineered (parsing failures are
    skipped rather than crashing the app).
    """
    df = df.copy()
    engineered = []

    for col in datetime_columns:
        if col not in df.columns:
            continue
        try:
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
        except (ValueError, TypeError):
            continue

        if parsed.notna().mean() < 0.5:
            continue  # too many unparseable values to be a real date column

        df[f"{col}_year"] = parsed.dt.year
        df[f"{col}_month"] = parsed.dt.month
        df[f"{col}_day"] = parsed.dt.day
        df[f"{col}_dayofweek"] = parsed.dt.dayofweek
        df = df.drop(columns=[col])
        engineered.append(col)

    return df, engineered
