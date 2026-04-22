"""Integration tests: end-to-end auto_research with real data."""
import importlib.util
import os

os.environ.setdefault("LLM_API_KEY", "test-key")

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from auton.agents.orchestrator import OrchestratorAgent
from auton.memory.store import MemoryStore
from auton.tools.analysis.report_generator import ReportGenerator
from auton.tools.data.problem_analyzer import ProblemAnalyzer
from auton.tools.data.profiler import profile_data
from auton.tools.search.tabular_search import TabularSearch

has_autogluon = importlib.util.find_spec("autogluon") is not None

FIXTURES = Path(__file__).parent / "fixtures"


def _make_mock_memory():
    return MemoryStore()


def _make_mock_llm():
    """Create a mock LLM client to avoid Anthropic dependency."""
    return MagicMock()


class TestEndToEndClassification:
    """End-to-end test: Iris classification."""

    @pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
    def test_profile_detect_and_classify(self, tmp_path):
        # 1. Profile
        profile = profile_data(FIXTURES / "iris.csv")
        assert profile["n_rows"] == 150
        assert profile["n_columns"] == 5

        # 2. Detect problem
        analyzer = ProblemAnalyzer()
        analysis = analyzer.analyze(profile, "species", data_path=FIXTURES / "iris.csv")
        assert analysis["task_type"] == "classification"

        # 3. Run tabular search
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

    @pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
    def test_auto_research_iris(self, tmp_path):
        memory = _make_mock_memory()
        llm = _make_mock_llm()
        orch = OrchestratorAgent(memory=memory, output_dir=tmp_path, llm_client=llm)
        result = orch.auto_research(
            data_path=str(FIXTURES / "iris.csv"),
            target="species",
            max_iterations=1,
            preset="medium_quality",
            time_limit=30,
        )
        assert result["status"] == "completed"
        assert result["task_type"] in ("classification", "multiclass")
        assert len(result["experiments"]) >= 1
        assert result["experiments"][0]["search_result"].get("best_model")

    def test_auto_research_7step_flow(self, tmp_path):
        """Verify the 7-step flow: FE step executed, Optuna trigger logic."""
        memory = _make_mock_memory()
        llm = _make_mock_llm()
        # Mock feature_engineer.run to avoid LLM call
        llm.chat.return_value = {"content": '{"strategies": []}'}
        orch = OrchestratorAgent(memory=memory, output_dir=tmp_path, llm_client=llm)

        # Mock _tool_run_experiment to avoid AutoGluon dependency
        mock_exp_result = {
            "status": "success",
            "experiment_id": "exp_mock",
            "task_type": "classification",
            "search_result": {
                "best_model": "LightGBM",
                "leaderboard": [
                    {"model": "LightGBM", "score_test": 0.96},
                    {"model": "XGBoost", "score_test": 0.958},
                ],
            },
            "output_dir": str(tmp_path / "exp_mock"),
        }
        (tmp_path / "exp_mock").mkdir()
        orch._tool_run_experiment = MagicMock(return_value=mock_exp_result)

        result = orch.auto_research(
            data_path=str(FIXTURES / "iris.csv"),
            target="species",
            max_iterations=1,
            preset="medium_quality",
            time_limit=30,
        )

        assert result["status"] == "completed"
        # FE was attempted (may fail since parquet depends on env, but key should exist)
        assert "feature_engineering" in result
        assert "optuna_refine" in result


class TestEndToEndRegression:
    """End-to-end test: Housing regression."""

    @pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
    def test_profile_detect_and_regress(self, tmp_path):
        profile = profile_data(FIXTURES / "housing.csv")
        assert profile["n_rows"] == 500

        analyzer = ProblemAnalyzer()
        analysis = analyzer.analyze(profile, "price", data_path=FIXTURES / "housing.csv")
        assert analysis["task_type"] == "regression"

        search = TabularSearch(
            train_path=FIXTURES / "housing.csv",
            target="price",
            output_dir=tmp_path,
            preset="medium_quality",
            time_limit=30,
        )
        result = search.run()
        assert "best_model" in result
        assert result["problem_type"] == "regression"

    @pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
    def test_auto_research_housing(self, tmp_path):
        memory = _make_mock_memory()
        llm = _make_mock_llm()
        orch = OrchestratorAgent(memory=memory, output_dir=tmp_path, llm_client=llm)
        result = orch.auto_research(
            data_path=str(FIXTURES / "housing.csv"),
            target="price",
            max_iterations=1,
            preset="medium_quality",
            time_limit=30,
        )
        assert result["status"] == "completed"
        assert result["task_type"] == "regression"


class TestEndToEndTimeSeries:
    """End-to-end test: Air Passengers time series."""

    def test_profile_detect_timeseries(self, tmp_path):
        profile = profile_data(FIXTURES / "air_passengers.csv")
        assert profile["n_rows"] == 144

        analyzer = ProblemAnalyzer()
        analysis = analyzer.analyze(
            profile, "passengers", data_path=FIXTURES / "air_passengers.csv"
        )
        assert analysis["task_type"] == "timeseries"

    @pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
    def test_auto_research_timeseries(self, tmp_path):
        memory = _make_mock_memory()
        llm = _make_mock_llm()
        orch = OrchestratorAgent(memory=memory, output_dir=tmp_path, llm_client=llm)
        result = orch.auto_research(
            data_path=str(FIXTURES / "air_passengers.csv"),
            target="passengers",
            timestamp="date",
            max_iterations=1,
            preset="fast_training",
            time_limit=30,
        )
        assert result["status"] == "completed"
        assert result["task_type"] == "timeseries"


class TestReportGeneration:
    """Test report generation from experiment results."""

    def test_report_from_classification(self, tmp_path):
        rg = ReportGenerator()
        results = {
            "profile": {
                "n_rows": 150,
                "n_columns": 5,
                "time_column_candidates": [],
                "frequency": None,
            },
            "search_result": {
                "best_model": "LightGBM",
                "leaderboard": [
                    {"model": "LightGBM", "score_test": 0.967, "score_val": 0.960},
                ],
            },
            "task_type": "classification",
        }
        report_path = rg.generate("exp_test_cls", results, tmp_path)
        assert report_path.exists()
        html = report_path.read_text()
        assert "LightGBM" in html
        assert "exp_test_cls" in html


class TestMultiDatasetDetection:
    """Test problem detection across all datasets."""

    def test_all_datasets_detected(self):
        datasets = [
            ("iris.csv", "species", "classification"),
            ("housing.csv", "price", "regression"),
            ("air_passengers.csv", "passengers", "timeseries"),
            ("titanic.csv", "survived", "classification"),
        ]
        analyzer = ProblemAnalyzer()
        for filename, target, expected_type in datasets:
            profile = profile_data(FIXTURES / filename)
            result = analyzer.analyze(profile, target, data_path=FIXTURES / filename)
            assert result["task_type"] == expected_type, (
                f"{filename}: expected {expected_type}, got {result['task_type']}"
            )
