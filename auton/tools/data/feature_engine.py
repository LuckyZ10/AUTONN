# auton/tools/data/feature_engine.py
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def apply_strategies(df: pd.DataFrame, strategies: List[Dict]) -> pd.DataFrame:
    """Apply a list of feature-engineering strategies to a DataFrame."""
    result = df.copy()
    for s in strategies:
        stype = s["type"]
        if stype == "lag":
            result = _apply_lag(result, s["columns"], s["lags"])
        elif stype == "rolling":
            result = _apply_rolling(result, s["columns"], s["windows"], s.get("funcs", ["mean"]))
        elif stype == "diff":
            result = _apply_diff(result, s["columns"], s.get("order", 1))
        elif stype == "encode":
            result = _apply_encode(result, s["columns"], s["method"])
        elif stype == "scale":
            result = _apply_scale(result, s["columns"], s["method"])
        elif stype == "impute":
            result = _apply_impute(result, s["columns"], s["method"])
        elif stype == "calendar":
            result = _apply_calendar(result, s["column"])
    return result


def _apply_lag(df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
    for col in columns:
        for lag in lags:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return df


def _apply_rolling(
    df: pd.DataFrame, columns: List[str], windows: List[int], funcs: List[str]
) -> pd.DataFrame:
    for col in columns:
        for w in windows:
            for func in funcs:
                rolled = df[col].rolling(window=w)
                if func == "mean":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.mean()
                elif func == "std":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.std()
                elif func == "min":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.min()
                elif func == "max":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.max()
    return df


def _apply_diff(df: pd.DataFrame, columns: List[str], order: int) -> pd.DataFrame:
    for col in columns:
        df[f"{col}_diff_{order}"] = df[col].diff(order)
    return df


def _apply_encode(df: pd.DataFrame, columns: List[str], method: str) -> pd.DataFrame:
    if method == "label":
        le = LabelEncoder()
        for col in columns:
            df[col] = le.fit_transform(df[col].astype(str))
    elif method == "onehot":
        df = pd.get_dummies(df, columns=columns, dtype=float)
    return df


def _apply_scale(df: pd.DataFrame, columns: List[str], method: str) -> pd.DataFrame:
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df


def _apply_impute(df: pd.DataFrame, columns: List[str], method: str) -> pd.DataFrame:
    for col in columns:
        if method == "forward":
            df[col] = df[col].ffill()
        elif method == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif method == "median":
            df[col] = df[col].fillna(df[col].median())
    return df


def _apply_calendar(df: pd.DataFrame, column: str) -> pd.DataFrame:
    dt = pd.to_datetime(df[column])
    df[f"{column}_year"] = dt.dt.year
    df[f"{column}_month"] = dt.dt.month
    df[f"{column}_day"] = dt.dt.day
    df[f"{column}_dayofweek"] = dt.dt.dayofweek
    return df


class FeatureEngineer:
    """LLM-driven feature engineering: generate strategies from a data profile, then apply them."""

    def __init__(self, llm_client: Any) -> None:
        self.llm = llm_client

    def generate_strategies(
        self, profile: Dict, target: str, task_type: str
    ) -> List[Dict]:
        prompt = self._build_prompt(profile, target, task_type)
        response = self.llm.chat(
            messages=[{"role": "user", "content": prompt}], temperature=0.3
        )
        return self._parse_response(response["content"])

    def run(
        self,
        data_path: Path,
        target: str,
        task_type: str,
        profile: Optional[Dict] = None,
        output_dir: Optional[Path] = None,
    ) -> Dict:
        from auton.tools.data.profiler import profile_data

        if profile is None:
            profile = profile_data(data_path)
        strategies = self.generate_strategies(profile, target, task_type)
        df = pd.read_csv(data_path)
        shape_before = list(df.shape)
        df = apply_strategies(df, strategies)
        shape_after = list(df.shape)
        if output_dir is None:
            output_dir = data_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        processed_path = output_dir / "processed.parquet"
        df.to_parquet(processed_path, index=False)
        return {
            "processed_path": str(processed_path),
            "strategies_applied": strategies,
            "shape_before": shape_before,
            "shape_after": shape_after,
        }

    def _build_prompt(
        self, profile: Dict, target: str, task_type: str
    ) -> str:
        cols_info = []
        for col in profile.get("columns", []):
            dtype = profile.get("dtypes", {}).get(col, "unknown")
            missing = profile.get("missing_rates", {}).get(col, 0)
            cols_info.append(f"  - {col}: dtype={dtype}, missing_rate={missing:.2f}")
        return (
            "You are a feature engineering expert. "
            "Given this dataset profile, suggest feature engineering strategies.\n"
            f"Task type: {task_type}\n"
            f"Target column: {target}\n"
            f"Rows: {profile.get('n_rows')}, Columns: {profile.get('n_columns')}\n"
            "Columns:\n"
            + "\n".join(cols_info)
            + f"\nTime columns: {profile.get('time_column_candidates', [])}\n"
            f"Frequency: {profile.get('frequency')}\n\n"
            'Return ONLY valid JSON with this exact format (no markdown, no explanation):\n'
            '{"strategies": [\n'
            '  {"type": "lag", "columns": ["col"], "lags": [1, 7]},\n'
            '  {"type": "rolling", "columns": ["col"], "windows": [7], "funcs": ["mean"]},\n'
            '  {"type": "encode", "columns": ["col"], "method": "label"},\n'
            '  {"type": "scale", "columns": ["col"], "method": "standard"},\n'
            '  {"type": "impute", "columns": ["col"], "method": "mean"},\n'
            '  {"type": "calendar", "column": "date_col"},\n'
            '  {"type": "diff", "columns": ["col"], "order": 1}\n'
            "]}\n\n"
            "Pick only strategies that make sense for this data. Return 2-5 strategies."
        )

    def _parse_response(self, content: str) -> List[Dict]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        data = json.loads(text)
        return data.get("strategies", [])
