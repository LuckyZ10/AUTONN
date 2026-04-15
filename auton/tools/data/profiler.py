import warnings
from pathlib import Path
from typing import Dict, List

import pandas as pd


def profile_data(data_path: Path) -> Dict:
    df = pd.read_csv(data_path)
    n_rows, n_columns = df.shape
    columns = list(df.columns)
    dtypes = {col: str(df[col].dtype) for col in columns}
    missing_rates = {col: float(df[col].isnull().mean()) for col in columns}

    time_column_candidates = _detect_time_columns(df)
    frequency = None
    if time_column_candidates:
        freq = _infer_frequency(df, time_column_candidates[0])
        frequency = freq

    numeric_stats = {}
    for col in df.select_dtypes(include=["number"]).columns:
        numeric_stats[col] = {
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
        }

    return {
        "n_rows": n_rows,
        "n_columns": n_columns,
        "columns": columns,
        "dtypes": dtypes,
        "missing_rates": missing_rates,
        "time_column_candidates": time_column_candidates,
        "frequency": frequency,
        "numeric_stats": numeric_stats,
    }


def _detect_time_columns(df: pd.DataFrame) -> List[str]:
    candidates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            candidates.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            continue
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    converted = pd.to_datetime(df[col], errors="coerce")
                if converted.notna().sum() == len(df):
                    candidates.append(col)
            except (ValueError, TypeError):
                pass
    return candidates


def _infer_frequency(df: pd.DataFrame, time_col: str) -> str:
    ts = pd.to_datetime(df[time_col]).sort_values()
    if len(ts) < 3:
        return "unknown"
    inferred = pd.infer_freq(ts)
    return inferred if inferred else "irregular"
