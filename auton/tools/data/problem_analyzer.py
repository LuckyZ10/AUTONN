from typing import Dict, List, Optional
from pathlib import Path
import pandas as pd


class ProblemAnalyzer:
    """Automatically detect the ML problem type from data profile and target column."""

    def analyze(self, profile: Dict, target: str, data_path: Optional[Path] = None) -> Dict:
        columns = profile.get("columns", [])
        dtypes = profile.get("dtypes", {})
        n_rows = profile.get("n_rows", 0)
        time_candidates = profile.get("time_column_candidates", [])
        frequency = profile.get("frequency")

        is_timeseries = False
        if time_candidates and frequency and frequency not in ("unknown", "irregular"):
            is_timeseries = True

        if not target or target not in columns:
            return self._clustering_result(profile)

        target_dtype = dtypes.get(target, "")

        if data_path and data_path.exists():
            df = pd.read_csv(data_path)
            n_unique = df[target].nunique()
            unique_ratio = n_unique / max(len(df), 1)
        else:
            n_unique = profile.get("numeric_stats", {}).get(target, {}).get("max", 100) if target_dtype.startswith(("int", "float")) else 10
            unique_ratio = n_unique / max(n_rows, 1)

        if is_timeseries and time_candidates:
            return self._timeseries_result(target, frequency, time_candidates)
        elif target_dtype.startswith(("object", "category", "string")) or target_dtype == "bool":
            return self._classification_result(target, n_unique)
        elif target_dtype.startswith("int") and n_unique <= 20 and unique_ratio < 0.05:
            return self._classification_result(target, n_unique)
        else:
            return self._regression_result(target, n_rows)

    def _timeseries_result(self, target, frequency, time_candidates):
        return {
            "task_type": "timeseries",
            "sub_type": None,
            "metric": "MAPE",
            "suggested_models": ["Chronos", "TFT", "DeepAR", "AutoGluon-TS", "LightGBM", "Prophet"],
            "split_strategy": "time_based",
            "reasoning": f"Detected time series with frequency={frequency}, time columns={time_candidates}",
        }

    def _classification_result(self, target, n_unique):
        sub = "binary" if n_unique <= 2 else "multiclass"
        metric = "roc_auc" if n_unique == 2 else "accuracy"
        models = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "NeuralNet"]
        return {
            "task_type": "classification",
            "sub_type": sub,
            "metric": metric,
            "suggested_models": models,
            "split_strategy": "stratified",
            "reasoning": f"Target '{target}' has {n_unique} unique values -> {sub} classification",
        }

    def _regression_result(self, target, n_rows):
        return {
            "task_type": "regression",
            "sub_type": None,
            "metric": "RMSE",
            "suggested_models": ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "NeuralNet"],
            "split_strategy": "random",
            "reasoning": f"Target '{target}' is continuous numeric -> regression",
        }

    def _clustering_result(self, profile):
        return {
            "task_type": "clustering",
            "sub_type": None,
            "metric": "silhouette",
            "suggested_models": ["KMeans", "DBSCAN", "GMM"],
            "split_strategy": "none",
            "reasoning": "No target column specified -> unsupervised clustering",
        }
