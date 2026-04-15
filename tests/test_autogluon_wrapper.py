from pathlib import Path

from auton.tools.search.autogluon_wrapper import TimeSeriesSearch

FIXTURES = Path(__file__).parent / "fixtures"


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
