import importlib.util
import os

os.environ["OPENAI_API_KEY"] = "test-key"

from pathlib import Path

import pytest

from auton.tools.search.tabular_search import TabularSearch

has_autogluon = importlib.util.find_spec("autogluon") is not None

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
def test_tabular_classification(tmp_path):
    """Test classification on iris dataset."""
    search = TabularSearch(
        train_path=FIXTURES / "iris.csv",
        target="species",
        output_dir=tmp_path,
        preset="medium_quality",
        time_limit=30,
    )
    result = search.run()
    assert "leaderboard" in result
    assert "best_model" in result
    assert result["problem_type"] == "multiclass"
    assert (tmp_path / "model").exists()


@pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
def test_tabular_regression(tmp_path):
    """Test regression on housing dataset."""
    search = TabularSearch(
        train_path=FIXTURES / "housing.csv",
        target="price",
        output_dir=tmp_path,
        preset="medium_quality",
        time_limit=30,
    )
    result = search.run()
    assert "leaderboard" in result
    assert "best_model" in result
    assert result["problem_type"] == "regression"
