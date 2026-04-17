# tests/test_feature_engine.py
import pandas as pd

from auton.tools.data.feature_engine import apply_strategies


def test_apply_lag_strategy():
    df = pd.DataFrame({"sales": [1.0, 2.0, 3.0, 4.0, 5.0]})
    strategies = [{"type": "lag", "columns": ["sales"], "lags": [1, 2]}]
    result = apply_strategies(df, strategies)
    assert "sales_lag_1" in result.columns
    assert "sales_lag_2" in result.columns
    assert result["sales_lag_1"].iloc[1] == 1.0


def test_apply_rolling_strategy():
    df = pd.DataFrame({"sales": [1.0, 2.0, 3.0, 4.0, 5.0]})
    strategies = [{"type": "rolling", "columns": ["sales"], "windows": [3], "funcs": ["mean"]}]
    result = apply_strategies(df, strategies)
    assert "sales_rolling_3_mean" in result.columns


def test_apply_encode_strategy():
    df = pd.DataFrame({"cat": ["a", "b", "a", "c"]})
    strategies = [{"type": "encode", "columns": ["cat"], "method": "label"}]
    result = apply_strategies(df, strategies)
    assert result["cat"].dtype in ("int32", "int64", "float64")


def test_apply_scale_strategy():
    df = pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
    strategies = [{"type": "scale", "columns": ["val"], "method": "standard"}]
    result = apply_strategies(df, strategies)
    assert abs(result["val"].mean()) < 1e-10


def test_apply_impute_strategy():
    df = pd.DataFrame({"val": [1.0, None, 3.0]})
    strategies = [{"type": "impute", "columns": ["val"], "method": "mean"}]
    result = apply_strategies(df, strategies)
    assert result["val"].iloc[1] == 2.0


def test_apply_calendar_strategy():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5)})
    strategies = [{"type": "calendar", "column": "date"}]
    result = apply_strategies(df, strategies)
    assert "date_year" in result.columns
    assert "date_month" in result.columns


def test_apply_diff_strategy():
    df = pd.DataFrame({"sales": [10.0, 20.0, 35.0]})
    strategies = [{"type": "diff", "columns": ["sales"], "order": 1}]
    result = apply_strategies(df, strategies)
    assert "sales_diff_1" in result.columns
    assert result["sales_diff_1"].iloc[1] == 10.0
