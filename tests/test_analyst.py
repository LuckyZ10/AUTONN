import os
os.environ["OPENAI_API_KEY"] = "test-key"

import numpy as np
from pathlib import Path
from unittest.mock import MagicMock
from auton.agents.analyst import AnalystAgent
from auton.tools.analysis.evaluator import ModelEvaluator
from auton.tools.analysis.report_generator import ReportGenerator


def _make_analyst():
    memory = MagicMock()
    return AnalystAgent(memory=memory)


def test_evaluator_classification():
    ev = ModelEvaluator()
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    metrics = ev.evaluate_predictions(y_true, y_pred, "classification")
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert metrics["accuracy"] == 0.8


def test_evaluator_regression():
    ev = ModelEvaluator()
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 2.2, 2.8, 4.1])
    metrics = ev.evaluate_predictions(y_true, y_pred, "regression")
    assert "rmse" in metrics
    assert "mae" in metrics
    assert "r2" in metrics


def test_report_generator(tmp_path):
    rg = ReportGenerator()
    results = {
        "profile": {"n_rows": 100, "n_columns": 5, "time_column_candidates": [], "frequency": None},
        "search_result": {
            "best_model": "LightGBM",
            "leaderboard": [
                {"model": "LightGBM", "score_test": 0.95, "score_val": 0.93},
                {"model": "XGBoost", "score_test": 0.93, "score_val": 0.91},
            ],
        },
        "task_type": "classification",
    }
    report_path = rg.generate("exp_test", results, tmp_path)
    assert report_path.exists()
    content = report_path.read_text()
    assert "LightGBM" in content
    assert "exp_test" in content


def test_analyst_generate_report(tmp_path):
    analyst = _make_analyst()
    results = {
        "profile": {"n_rows": 100, "n_columns": 5, "time_column_candidates": [], "frequency": None},
        "search_result": {"best_model": "XGBoost", "leaderboard": []},
        "task_type": "regression",
    }
    report_path = analyst.generate_report("exp_001", results, tmp_path)
    assert report_path.exists()


def test_analyst_compare():
    analyst = _make_analyst()
    results = [
        {"model_name": "A", "metrics": {"rmse": 1.5}},
        {"model_name": "B", "metrics": {"rmse": 1.2}},
    ]
    comparison = analyst.compare_experiments(results)
    assert comparison["best_model"] == "B"
