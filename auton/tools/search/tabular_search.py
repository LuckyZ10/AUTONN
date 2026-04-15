from pathlib import Path
from typing import Dict, Optional

import pandas as pd

try:
    from autogluon.tabular import TabularPredictor
except ImportError:
    TabularPredictor = None


class TabularSearch:
    """AutoGluon TabularPredictor wrapper for classification and regression."""

    def __init__(
        self,
        train_path: Path,
        target: str,
        output_dir: Path,
        preset: str = "medium_quality",
        time_limit: int = 300,
        problem_type: str = "auto",  # auto, binary, multiclass, regression
        eval_metric: Optional[str] = None,
    ):
        if TabularPredictor is None:
            raise RuntimeError("autogluon.tabular is not installed")
        self.train_path = Path(train_path)
        self.target = target
        self.output_dir = Path(output_dir)
        self.preset = preset
        self.time_limit = time_limit
        self.problem_type = problem_type
        self.eval_metric = eval_metric

    @staticmethod
    def _infer_problem_type(series: "pd.Series") -> str:
        nunique = series.nunique()
        dtype = series.dtype
        if pd.api.types.is_numeric_dtype(dtype) and nunique > 15:
            return "regression"
        if nunique == 2:
            return "binary"
        return "multiclass"

    def run(self) -> Dict:
        df = pd.read_csv(self.train_path)

        problem_type = self.problem_type
        if problem_type == "auto":
            problem_type = self._infer_problem_type(df[self.target])

        # Auto split: 80/20
        from sklearn.model_selection import train_test_split

        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

        predictor = TabularPredictor(
            label=self.target,
            path=str(self.output_dir / "model"),
            problem_type=problem_type,
            eval_metric=self.eval_metric,
        )

        # Exclude XGB to avoid sklearn 1.6+ / xgboost 2.x __sklearn_tags__ crash
        excluded_models = ["XGB", "FASTAI"]

        predictor.fit(
            train_data=train_df,
            presets=self.preset,
            time_limit=self.time_limit,
            excluded_model_types=excluded_models,
        )

        # Evaluate on test set
        perf = predictor.evaluate(test_df, silent=True)
        leaderboard = predictor.leaderboard(test_df, silent=True)
        best_model = predictor.model_best

        # Feature importance
        try:
            importance = predictor.feature_importance(test_df, silent=True)
            top_features = importance.head(10).to_dict()
        except Exception:
            top_features = {}

        return {
            "leaderboard": leaderboard.to_dict(orient="records"),
            "best_model": best_model,
            "test_performance": {
                k: float(v) if hasattr(v, "__float__") else str(v)
                for k, v in perf.items()
            },
            "top_features": top_features,
            "output_dir": str(self.output_dir),
            "problem_type": predictor.problem_type,
        }
