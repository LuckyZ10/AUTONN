import importlib.util
from pathlib import Path

import pytest

from auton.tools.search.autogluon_wrapper import TimeSeriesSearch

has_autogluon = importlib.util.find_spec("autogluon") is not None

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.skipif(not has_autogluon, reason="autogluon not installed")
def test_timeseries_search_fit_and_save(tmp_path):
    search = TimeSeriesSearch(
        train_path=FIXTURES / "sample.csv",
        target="sales",
        timestamp="date",
        id_column="category",
        output_dir=tmp_path,
        preset="fast_training",
        time_limit=30,
    )
    result = search.run()
    assert "leaderboard" in result
    assert "best_model" in result
    assert (tmp_path / "model").exists()
