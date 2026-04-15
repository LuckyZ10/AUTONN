from pathlib import Path
from unittest.mock import MagicMock

from auton.agents.experimenter import ExperimenterAgent
from auton.memory.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures"


def _make_mock_memory():
    client = MagicMock()
    client.add = MagicMock()
    client.search = MagicMock(return_value={"results": []})
    return MemoryStore(client=client)


def test_experimenter_runs_full_pipeline(tmp_path):
    memory = _make_mock_memory()
    agent = ExperimenterAgent(
        memory=memory,
        experiment_id="exp_test_001",
        output_dir=tmp_path,
    )
    result = agent.run(
        data_path=FIXTURES / "sample.csv",
        target="sales",
        timestamp="date",
        id_column="category",
        preset="fast_training",
        time_limit=30,
    )
    assert result["status"] == "success"
    assert "profile" in result
    assert "search_result" in result
    assert (tmp_path / "exp_test_001" / "models" / "model").exists()
