import os
os.environ["OPENAI_API_KEY"] = "test-key"

from unittest.mock import patch, MagicMock
from auton.agents.researcher import ResearcherAgent


def _make_agent():
    mock_memory = MagicMock()
    return ResearcherAgent(memory=mock_memory)


def test_suggest_models_classification():
    agent = _make_agent()
    models = agent.suggest_models("classification")
    assert len(models) >= 3
    assert any(m["name"] == "LightGBM" for m in models)


def test_suggest_models_timeseries():
    agent = _make_agent()
    models = agent.suggest_models("timeseries")
    assert len(models) >= 3
    assert any(m["name"] == "PatchTST" for m in models)


def test_evaluate_feasibility_large_data():
    agent = _make_agent()
    profile = {"n_rows": 5000, "n_columns": 20}
    result = agent.evaluate_feasibility("FT-Transformer", profile)
    assert result["feasible"] is True


def test_evaluate_feasibility_small_data_transformer():
    agent = _make_agent()
    profile = {"n_rows": 100, "n_columns": 5}
    # Use a name that triggers both penalty conditions
    result = agent.evaluate_feasibility("DeepTransformerNet", profile)
    assert result["feasible"] is False


def test_search_papers_with_mock():
    """Test paper search with mocked arXiv API."""
    agent = _make_agent()
    
    mock_papers = [
        {"title": "Test Paper", "authors": ["Author A"], "abstract": "Abstract", "url": "http://arxiv.org/abs/1234", "published": "2024-01-01", "categories": ["cs.LG"]}
    ]
    
    with patch.object(agent.searcher, "search", return_value=mock_papers):
        papers = agent.search_papers("time series transformer")
        assert len(papers) == 1
        assert papers[0]["title"] == "Test Paper"
