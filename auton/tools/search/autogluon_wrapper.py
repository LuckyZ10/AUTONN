from pathlib import Path
from typing import Dict

import pandas as pd


try:
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
except ImportError:
    TimeSeriesDataFrame = None
    TimeSeriesPredictor = None


class TimeSeriesSearch:
    def __init__(
        self,
        train_path: Path,
        target: str,
        timestamp: str,
        id_column: str,
        output_dir: Path,
        preset: str = "medium_quality",
        time_limit: int = 300,
        eval_metric: str = "MAPE",
    ):
        self.train_path = Path(train_path)
        self.target = target
        self.timestamp = timestamp
        self.id_column = id_column
        self.output_dir = Path(output_dir)
        self.preset = preset
        self.time_limit = time_limit
        self.eval_metric = eval_metric

    def run(self) -> Dict:
        if TimeSeriesPredictor is None:
            raise RuntimeError("autogluon.timeseries is not installed")

        df = pd.read_csv(self.train_path)
        df[self.timestamp] = pd.to_datetime(df[self.timestamp])

        df_renamed = df.rename(
            columns={
                self.id_column: "item_id",
                self.timestamp: "timestamp",
                self.target: "target",
            }
        )
        ts_df = TimeSeriesDataFrame.from_data_frame(
            df_renamed,
            id_column="item_id",
            timestamp_column="timestamp",
        )

        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(self.output_dir / "model"),
            eval_metric=self.eval_metric,
        )

        predictor.fit(
            ts_df,
            presets=self.preset,
            time_limit=self.time_limit,
        )

        leaderboard = predictor.leaderboard(ts_df, silent=True)
        best_model = predictor.model_best

        return {
            "leaderboard": leaderboard.to_dict(orient="records"),
            "best_model": best_model,
            "output_dir": str(self.output_dir),
        }
