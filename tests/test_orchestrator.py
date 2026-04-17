import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from auton.agents.orchestrator import OrchestratorAgent
from auton.memory.store import MemoryStore

has_autogluon = importlib.util.find_spec("autogluon") is not None

FIXTURES = Path(__file__).parent / "fixtures"


def _make_mock_memory():
    client = MagicMock()
    client.add = MagicMock()
    client.search = MagicMock(return_value={"results": []})
    return MemoryStore(client=client)


# -------------------------------------------------------------------
# Existing tests (preserved)
# -------------------------------------------------------------------

def _make_orch(tmp_path, memory=None):
    memory = memory or _make_mock_memory()
    mock_llm = MagicMock()
    return OrchestratorAgent(memory=memory, output_dir=tmp_path, llm_client=mock_llm)


@pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
def test_orchestrator_runs_experiment_directly(tmp_path):
    orch = _make_orch(tmp_path)
    result = orch.run_experiment(
        data_path=FIXTURES / "sample.csv",
        target="sales",
        timestamp="date",
        id_column="category",
        preset="medium_quality",
        time_limit=30,
    )
    assert result["status"] == "success"
    assert "experiment_id" in result


@pytest.mark.asyncio
async def test_orchestrator_chat_with_tool_calls(mocker, tmp_path):
    memory = _make_mock_memory()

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


# -------------------------------------------------------------------
# New tests
# -------------------------------------------------------------------

def test_orchestrator_detects_classification(tmp_path):
    orch = _make_orch(tmp_path)
    result = orch._tool_detect_problem(
        data_path=str(FIXTURES / "iris.csv"),
        target="species",
    )
    assert result["task_type"] == "classification"


def test_orchestrator_detects_regression(tmp_path):
    orch = _make_orch(tmp_path)
    result = orch._tool_detect_problem(
        data_path=str(FIXTURES / "housing.csv"),
        target="price",
    )
    assert result["task_type"] == "regression"


@pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
def test_orchestrator_auto_research_classification(tmp_path):
    """Run auto_research on iris with max_iterations=1 and fast_training."""
    orch = _make_orch(tmp_path)
    result = orch.auto_research(
        data_path=str(FIXTURES / "iris.csv"),
        target="species",
        max_iterations=1,
        preset="medium_quality",
        time_limit=30,
    )
    assert result["status"] == "completed"
    assert result["task_type"] == "classification"
    assert result["total_iterations"] == 1
    assert len(result["experiments"]) == 1
    assert result["experiments"][0]["status"] == "success"
    assert "report_path" in result
    # Check overall results file was saved
    assert (tmp_path / "auto_research_results.json").exists()


def test_orchestrator_has_feature_engine_tool(tmp_path):
    orch = _make_orch(tmp_path)
    assert "engineer_features" in orch.tools


def test_orchestrator_has_optuna_tools(tmp_path):
    orch = _make_orch(tmp_path)
    assert "optuna_quick_search" in orch.tools
