# tests/test_optuna_search.py
import importlib.util

import pytest

has_optuna = importlib.util.find_spec("optuna") is not None
has_lightgbm = importlib.util.find_spec("lightgbm") is not None
has_deps = has_optuna and has_lightgbm


@pytest.mark.skipif(not has_deps, reason="optuna/lightgbm not installed")
def test_standalone_classification(tmp_path):
    import pandas as pd
    from sklearn.datasets import make_classification

    from auton.tools.search.optuna_search import OptunaSearch

    X, y = make_classification(
        n_samples=200, n_features=10, n_classes=2, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    data_path = tmp_path / "cls.csv"
    df.to_csv(data_path, index=False)

    search = OptunaSearch(mode="standalone")
    result = search.run(
        data_path=data_path,
        target="target",
        task_type="classification",
        n_trials=5,
    )

    assert result["status"] == "completed"
    assert "best_params" in result
    assert "best_score" in result
    assert result["mode"] == "standalone"
    assert result["n_trials"] <= 5


@pytest.mark.skipif(not has_deps, reason="optuna/lightgbm not installed")
def test_standalone_regression(tmp_path):
    import pandas as pd
    from sklearn.datasets import make_regression

    from auton.tools.search.optuna_search import OptunaSearch

    X, y = make_regression(n_samples=200, n_features=10, random_state=42)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    data_path = tmp_path / "reg.csv"
    df.to_csv(data_path, index=False)

    search = OptunaSearch(mode="standalone")
    result = search.run(
        data_path=data_path,
        target="target",
        task_type="regression",
        n_trials=5,
    )

    assert result["status"] == "completed"
    assert result["best_score"] is not None


def test_optuna_import_guard():
    """Module should be importable even without optuna/lightgbm."""
    from auton.tools.search.optuna_search import OptunaSearch

    assert OptunaSearch is not None


@pytest.mark.skipif(not has_deps, reason="optuna/lightgbm not installed")
def test_refine_mode_classification(tmp_path):
    import pandas as pd
    from sklearn.datasets import make_classification
    from auton.tools.search.optuna_search import OptunaSearch

    X, y = make_classification(
        n_samples=200, n_features=10, n_classes=2, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    data_path = tmp_path / "cls.csv"
    df.to_csv(data_path, index=False)

    search = OptunaSearch(mode="refine")
    result = search.run(
        data_path=data_path,
        target="target",
        task_type="classification",
        n_trials=10,
        patience=5,
    )

    assert result["status"] == "completed"
    assert result["mode"] == "refine"
    assert "best_params" in result
    assert "seed_params" in result
    assert "improvement" in result
    assert "baseline_score" in result
    assert isinstance(result["improvement"], float)


@pytest.mark.skipif(not has_deps, reason="optuna/lightlbm not installed")
def test_early_stopping(tmp_path):
    import pandas as pd
    from sklearn.datasets import make_classification
    from auton.tools.search.optuna_search import OptunaSearch

    X, y = make_classification(
        n_samples=200, n_features=10, n_classes=2, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    data_path = tmp_path / "cls.csv"
    df.to_csv(data_path, index=False)

    search = OptunaSearch(mode="standalone")
    result = search.run(
        data_path=data_path,
        target="target",
        task_type="classification",
        n_trials=100,
        patience=2,
    )

    assert result["status"] == "completed"
    assert result["n_trials"] < 100
