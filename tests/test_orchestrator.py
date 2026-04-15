import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from auton.agents.orchestrator import OrchestratorAgent
from auton.memory.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures"


def _make_mock_memory():
    client = MagicMock()
    client.add = MagicMock()
    client.search = MagicMock(return_value={"results": []})
    return MemoryStore(client=client)


def test_orchestrator_runs_experiment_directly(tmp_path):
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


@pytest.mark.asyncio
async def test_orchestrator_chat_with_tool_calls(mocker, tmp_path):
    memory = _make_mock_memory()

    # Mock LLM: first call asks for run_experiment, second call gives summary
    mock_llm = mocker.MagicMock()
    mock_llm.chat.side_effect = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_experiment",
                        "arguments": json.dumps(
                            {
                                "data_path": str(FIXTURES / "sample.csv"),
                                "target": "sales",
                                "timestamp": "date",
                                "id_column": "category",
                                "preset": "fast_training",
                                "time_limit": 30,
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": "Experiment completed successfully. Best model found.",
        },
    ]

    orch = OrchestratorAgent(
        memory=memory,
        output_dir=tmp_path,
        llm_client=mock_llm,
    )
    reply = await orch.chat(
        [{"role": "user", "content": "Run experiment on my sales data"}]
    )
    assert "Experiment completed" in reply
    assert mock_llm.chat.call_count == 2
