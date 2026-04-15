import uuid
from pathlib import Path
from typing import Dict

from auton.agents.experimenter import ExperimenterAgent
from auton.memory.store import MemoryStore


class OrchestratorAgent:
    def __init__(self, memory: MemoryStore, output_dir: Path):
        self.memory = memory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_experiment(
        self,
        data_path: Path,
        target: str,
        timestamp: str,
        id_column: str,
        preset: str = "medium_quality",
        time_limit: int = 300,
    ) -> Dict:
        experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
        self.memory.add(
            f"Orchestrator starting experiment {experiment_id} with data={data_path}, target={target}",
            agent_id="orchestrator",
        )

        experimenter = ExperimenterAgent(
            memory=self.memory,
            experiment_id=experiment_id,
            output_dir=self.output_dir,
        )
        result = experimenter.run(
            data_path=data_path,
            target=target,
            timestamp=timestamp,
            id_column=id_column,
            preset=preset,
            time_limit=time_limit,
        )

        self.memory.add(
            f"Orchestrator completed experiment {experiment_id}. Best model: {result['search_result']['best_model']}",
            agent_id="orchestrator",
        )
        return result
