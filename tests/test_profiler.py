from pathlib import Path

from auton.tools.data.profiler import profile_data

FIXTURES = Path(__file__).parent / "fixtures"


def test_profile_data_returns_basic_info():
    result = profile_data(FIXTURES / "sample.csv")
    assert result["n_rows"] == 30
    assert result["n_columns"] == 3
    assert "sales" in result["columns"]
    assert result["dtypes"]["sales"] == "int64"


def test_profile_data_detects_missing():
    result = profile_data(FIXTURES / "sample.csv")
    assert result["missing_rates"]["sales"] == 0.0


def test_profile_data_detects_timeseries():
    result = profile_data(FIXTURES / "sample.csv")
    assert result["time_column_candidates"] == ["date"]
    assert result["frequency"] == "D"
