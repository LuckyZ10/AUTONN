import json
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import numpy as np


class ModelEvaluator:
    """Evaluate trained models and generate metrics."""
    
    def evaluate_predictions(self, y_true, y_pred, task_type: str) -> Dict:
        """Calculate metrics based on task type."""
        metrics = {}
        
        if task_type in ("classification", "binary", "multiclass"):
            from sklearn.metrics import accuracy_score, f1_score
            metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
            metrics["f1"] = float(f1_score(y_true, y_pred, average="weighted"))
        elif task_type == "regression":
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            metrics["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
            metrics["r2"] = float(r2_score(y_true, y_pred))
            # MAPE
            mask = y_true != 0
            if mask.sum() > 0:
                metrics["mape"] = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        elif task_type == "timeseries":
            from sklearn.metrics import mean_squared_error, mean_absolute_error
            metrics["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        
        return metrics
    
    def compare_models(self, results: List[Dict]) -> Dict:
        """Compare multiple model results."""
        if not results:
            return {"comparison": "no results to compare"}
        
        comparison = []
        for r in results:
            comparison.append({
                "model": r.get("model_name", "unknown"),
                "metrics": r.get("metrics", {}),
            })
        
        # Find best by first metric
        if comparison and comparison[0]["metrics"]:
            first_metric = list(comparison[0]["metrics"].keys())[0]
            best = min(comparison, key=lambda x: x["metrics"].get(first_metric, float("inf")))
            return {
                "comparison": comparison,
                "best_model": best["model"],
                "best_metric": best["metrics"],
            }
        
        return {"comparison": comparison}
