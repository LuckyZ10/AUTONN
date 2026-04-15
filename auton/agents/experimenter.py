from pathlib import Path
from typing import Dict

import pandas as pd

from auton.memory.store import MemoryStore
from auton.tools.data.profiler import profile_data
from auton.tools.search.autogluon_wrapper import TimeSeriesSearch


class ExperimenterAgent:
    def __init__(
        self,
        memory: MemoryStore,
        experiment_id: str,
        output_dir: Path,
    ):
        self.memory = memory
        self.experiment_id = experiment_id
        self.output_dir = Path(output_dir) / experiment_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        data_path: Path,
        target: str,
        timestamp: str,
        id_column: str,
        preset: str = "medium_quality",
        time_limit: int = 300,
    ) -> Dict:
        # 1. profile data
        profile = profile_data(data_path)
        self.memory.add(
            f"Profile for {self.experiment_id}: {profile['n_rows']} rows, "
            f"freq={profile.get('frequency')}, target={target}",
            agent_id="experimenter",
        )

        # 2. copy raw data
        raw_path = self.output_dir / "data" / "raw.parquet"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(data_path).to_parquet(raw_path, index=False)

        # 3. run search
        model_dir = self.output_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        search = TimeSeriesSearch(
            train_path=data_path,
            target=target,
            timestamp=timestamp,
            id_column=id_column,
            output_dir=model_dir,
            preset=preset,
            time_limit=time_limit,
        )
        search_result = search.run()

        self.memory.add(
            f"Search complete for {self.experiment_id}. Best model: {search_result['best_model']}",
            agent_id="experimenter",
        )

        return {
            "status": "success",
            "experiment_id": self.experiment_id,
            "profile": profile,
            "search_result": search_result,
            "output_dir": str(self.output_dir),
        }
