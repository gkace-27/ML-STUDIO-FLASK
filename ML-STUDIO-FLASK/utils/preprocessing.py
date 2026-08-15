"""
Data loading and preprocessing pipeline construction for AutoML Studio.

The preprocessing pipeline built here is always fit *inside* a scikit-learn
Pipeline on the training split only (see utils/automl.py), which is what
prevents test-set information from leaking into feature scaling/encoding.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class DatasetError(ValueError):
    """Raised for problems with an uploaded/loaded dataset that the user should fix."""


def load_dataset(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV or Excel file uploaded via st.file_uploader into a DataFrame,
    with friendly validation errors instead of raw tracebacks.
    """
    if uploaded_file is None:
        raise DatasetError("No file was provided.")

    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            raise DatasetError("Unsupported file type. Please upload a .csv, .xlsx, or .xls file.")
    except pd.errors.EmptyDataError:
        raise DatasetError("The uploaded file is empty.")
    except Exception as exc:  # noqa: BLE001 - surfaced as a friendly message
        raise DatasetError(f"Could not read the file: {exc}")

    if df.empty or df.shape[1] == 0:
        raise DatasetError("The dataset has no rows or columns.")

    return df


def remove_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop duplicate rows, returning the cleaned frame and count removed."""
    n_before = len(df)
    cleaned = df.drop_duplicates()
    return cleaned, n_before - len(cleaned)


def drop_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    return df.drop(columns=[c for c in columns if c in df.columns])


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that imputes + scales numeric columns and
    imputes + one-hot encodes categorical columns. Must be fit only on
    training data (handled by the caller's Pipeline).
    """
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", categorical_pipeline, categorical_features))

    if not transformers:
        return ColumnTransformer(transformers=[])

    return ColumnTransformer(transformers=transformers)
