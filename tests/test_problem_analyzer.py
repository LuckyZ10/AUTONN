import os

os.environ["OPENAI_API_KEY"] = "test-key"

from pathlib import Path

from auton.tools.data.problem_analyzer import ProblemAnalyzer
from auton.tools.data.profiler import profile_data

FIXTURES = Path(__file__).parent / "fixtures"


def test_classify_iris():
    profile = profile_data(FIXTURES / "iris.csv")
    analyzer = ProblemAnalyzer()
    result = analyzer.analyze(profile, "species", data_path=FIXTURES / "iris.csv")
    assert result["task_type"] == "classification"
    assert result["sub_type"] == "multiclass"
    assert "LightGBM" in result["suggested_models"]


def test_regression_housing():
    profile = profile_data(FIXTURES / "housing.csv")
    analyzer = ProblemAnalyzer()
    result = analyzer.analyze(profile, "price", data_path=FIXTURES / "housing.csv")
    assert result["task_type"] == "regression"
    assert result["metric"] == "RMSE"


def test_timeseries_air():
    profile = profile_data(FIXTURES / "air_passengers.csv")
    analyzer = ProblemAnalyzer()
    result = analyzer.analyze(profile, "passengers", data_path=FIXTURES / "air_passengers.csv")
    assert result["task_type"] == "timeseries"
    assert result["split_strategy"] == "time_based"


def test_classification_titanic():
    profile = profile_data(FIXTURES / "titanic.csv")
    analyzer = ProblemAnalyzer()
    result = analyzer.analyze(profile, "survived", data_path=FIXTURES / "titanic.csv")
    assert result["task_type"] == "classification"
    assert result["sub_type"] == "binary"


def test_no_target_clustering():
    profile = profile_data(FIXTURES / "iris.csv")
    analyzer = ProblemAnalyzer()
    result = analyzer.analyze(profile, "")
    assert result["task_type"] == "clustering"
