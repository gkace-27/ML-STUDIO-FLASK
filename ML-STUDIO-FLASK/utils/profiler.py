"""
Dataset profiling utilities for AutoML Studio.

These functions inspect a raw DataFrame (before any preprocessing) and
report on its shape, quality, and feature types so the user can see what
AutoML Studio is about to work with.
"""

import pandas as pd


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """High-level shape summary of the dataset."""
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_features": len(get_numeric_features(df)),
        "categorical_features": len(get_categorical_features(df)),
        "datetime_features": len(get_datetime_features(df)),
    }


def get_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing value count and percentage, sorted descending."""
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2) if len(df) else missing * 0
    out = pd.DataFrame({"Missing Count": missing, "Missing %": pct})
    return out[out["Missing Count"] > 0].sort_values("Missing Count", ascending=False)


def get_numeric_features(df: pd.DataFrame) -> list:
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_features(df: pd.DataFrame) -> list:
    numeric = set(get_numeric_features(df))
    datetime_cols = set(get_datetime_features(df))
    return [c for c in df.columns if c not in numeric and c not in datetime_cols]


def get_datetime_features(df: pd.DataFrame) -> list:
    """Columns already typed as datetime, plus object columns that parse cleanly as dates."""
    typed = df.select_dtypes(include="datetime").columns.tolist()
    candidates = []
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna().head(20)
        if sample.empty:
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                candidates.append(col)
        except (ValueError, TypeError):
            continue
    return typed + candidates


def get_duplicate_count(df: pd.DataFrame) -> int:
    return int(df.duplicated().sum())


def get_constant_columns(df: pd.DataFrame) -> list:
    """Columns with a single unique (non-null) value."""
    return [c for c in df.columns if df[c].nunique(dropna=True) <= 1]


def get_high_cardinality_columns(df: pd.DataFrame, threshold: int = 50) -> list:
    """Categorical-looking columns with more unique values than `threshold`."""
    cat_cols = get_categorical_features(df)
    return [c for c in cat_cols if df[c].nunique() > threshold]


def suggest_target_columns(df: pd.DataFrame, max_candidates: int = 5) -> list:
    """
    Heuristically rank columns as likely prediction targets: prefer
    low-cardinality non-ID-like columns, deprioritize columns that look
    like identifiers (very high cardinality or named *id/*_id/index).
    """
    scored = []
    n = len(df)
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if nunique <= 1 or nunique == n:
            continue
        name_lower = str(col).lower()
        looks_like_id = name_lower.endswith("id") or name_lower in {"index", "unnamed: 0"}
        if looks_like_id:
            continue
        # Favor columns with modest cardinality relative to dataset size.
        score = 1.0 - min(nunique / max(n, 1), 1.0)
        scored.append((col, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:max_candidates]]


def infer_problem_type(series: pd.Series) -> str:
    """Guess 'classification' or 'regression' for a candidate target column."""
    if pd.api.types.is_numeric_dtype(series):
        nunique = series.nunique(dropna=True)
        # Few distinct integer-like values still reads as classification.
        if nunique <= 15 and (series.dropna() % 1 == 0).all():
            return "classification"
        return "regression"
    return "classification"


def quality_flag(count: int, warn_at: int = 1, problem_at: int = 1) -> str:
    """Simple ✓ / ⚠ / ❌ flag helper for the data-quality panel."""
    if count == 0:
        return "✓ Good"
    if count < problem_at:
        return "⚠ Warning"
    return "⚠ Warning" if count < problem_at * 5 else "❌ Problem"
