from pathlib import Path
from unittest.mock import MagicMock

from auton.agents.orchestrator import OrchestratorAgent
from auton.memory.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures"


def _make_mock_memory():
    client = MagicMock()
    client.add = MagicMock()
    client.search = MagicMock(return_value={"results": []})
    return MemoryStore(client=client)


def test_orchestrator_runs_experiment(tmp_path):
    memory = _make_mock_memory()
    orch = OrchestratorAgent(memory=memory, output_dir=tmp_path)
    result = orch.run_experiment(
        data_path=FIXTURES / "sample.csv",
        target="sales",
        timestamp="date",
        id_column="category",
        preset="fast_training",
        time_limit=30,
    )
    assert result["status"] == "success"
    assert "experiment_id" in result
