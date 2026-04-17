# Phase 3 Implementation Plan — Feature Engineering + Optuna + IM

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add LLM-driven feature engineering, Optuna hyperparameter search, and WeChat IM integration to the AUTONN auto_research loop.

**Architecture:** Incremental extension — 3 new modules (`feature_engine`, `optuna_search`, `im/`), modifications to `orchestrator.py` (5→7 step loop) and `cli.py` (new `im` subcommand). All new capabilities registered as tools.

**Tech Stack:** pandas, optuna, lightgbm, ZhipuCodingClient (OpenAI SDK), asyncio

---

## Task 1: Feature Engineering — Core Transforms

**Files:**
- Create: `auton/tools/data/feature_engine.py`
- Create: `tests/test_feature_engine.py`

**Step 1: Write the failing test**

```python
# tests/test_feature_engine.py
import pandas as pd
from pathlib import Path
from auton.tools.data.feature_engine import FeatureEngineer, apply_strategies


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
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_feature_engine.py -v`
Expected: FAIL with ImportError

**Step 3: Write minimal implementation**

```python
# auton/tools/data/feature_engine.py
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


def apply_strategies(df: pd.DataFrame, strategies: List[Dict]) -> pd.DataFrame:
    """Apply a list of feature engineering strategies to a DataFrame."""
    result = df.copy()
    for s in strategies:
        stype = s["type"]
        if stype == "lag":
            result = _apply_lag(result, s["columns"], s["lags"])
        elif stype == "rolling":
            result = _apply_rolling(result, s["columns"], s["windows"], s.get("funcs", ["mean"]))
        elif stype == "diff":
            result = _apply_diff(result, s["columns"], s.get("order", 1))
        elif stype == "encode":
            result = _apply_encode(result, s["columns"], s["method"])
        elif stype == "scale":
            result = _apply_scale(result, s["columns"], s["method"])
        elif stype == "impute":
            result = _apply_impute(result, s["columns"], s["method"])
        elif stype == "calendar":
            result = _apply_calendar(result, s["column"])
    return result


def _apply_lag(df, columns, lags):
    for col in columns:
        for lag in lags:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return df


def _apply_rolling(df, columns, windows, funcs):
    for col in columns:
        for w in windows:
            for func in funcs:
                rolled = df[col].rolling(window=w)
                if func == "mean":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.mean()
                elif func == "std":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.std()
                elif func == "min":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.min()
                elif func == "max":
                    df[f"{col}_rolling_{w}_{func}"] = rolled.max()
    return df


def _apply_diff(df, columns, order):
    for col in columns:
        df[f"{col}_diff_{order}"] = df[col].diff(order)
    return df


def _apply_encode(df, columns, method):
    if method == "label":
        le = LabelEncoder()
        for col in columns:
            df[col] = le.fit_transform(df[col].astype(str))
    elif method == "onehot":
        df = pd.get_dummies(df, columns=columns, dtype=float)
    return df


def _apply_scale(df, columns, method):
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df


def _apply_impute(df, columns, method):
    for col in columns:
        if method == "forward":
            df[col] = df[col].ffill()
        elif method == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif method == "median":
            df[col] = df[col].fillna(df[col].median())
    return df


def _apply_calendar(df, column):
    dt = pd.to_datetime(df[column])
    df[f"{column}_year"] = dt.dt.year
    df[f"{column}_month"] = dt.dt.month
    df[f"{column}_day"] = dt.dt.day
    df[f"{column}_dayofweek"] = dt.dt.dayofweek
    return df


class FeatureEngineer:
    """LLM-driven feature engineering."""

    def __init__(self, llm_client):
        self.llm = llm_client

    def generate_strategies(self, profile: Dict, target: str, task_type: str) -> List[Dict]:
        prompt = self._build_prompt(profile, target, task_type)
        response = self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return self._parse_response(response["content"])

    def run(self, data_path: Path, target: str, task_type: str,
            profile: Optional[Dict] = None, output_dir: Optional[Path] = None) -> Dict:
        from auton.tools.data.profiler import profile_data

        if profile is None:
            profile = profile_data(data_path)

        strategies = self.generate_strategies(profile, target, task_type)
        df = pd.read_csv(data_path)
        shape_before = list(df.shape)
        df = apply_strategies(df, strategies)
        shape_after = list(df.shape)

        if output_dir is None:
            output_dir = data_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        processed_path = output_dir / "processed.parquet"
        df.to_parquet(processed_path, index=False)

        return {
            "processed_path": str(processed_path),
            "strategies_applied": strategies,
            "shape_before": shape_before,
            "shape_after": shape_after,
        }

    def _build_prompt(self, profile: Dict, target: str, task_type: str) -> str:
        cols_info = []
        for col in profile.get("columns", []):
            dtype = profile.get("dtypes", {}).get(col, "unknown")
            missing = profile.get("missing_rates", {}).get(col, 0)
            cols_info.append(f"  - {col}: dtype={dtype}, missing_rate={missing:.2f}")

        return f"""You are a feature engineering expert. Given this dataset profile, suggest feature engineering strategies.

Task type: {task_type}
Target column: {target}
Rows: {profile.get('n_rows')}, Columns: {profile.get('n_columns')}
Columns:
{chr(10).join(cols_info)}
Time columns: {profile.get('time_column_candidates', [])}
Frequency: {profile.get('frequency')}

Return ONLY valid JSON with this exact format (no markdown, no explanation):
{{"strategies": [
  {{"type": "lag", "columns": ["col"], "lags": [1, 7]}},
  {{"type": "rolling", "columns": ["col"], "windows": [7], "funcs": ["mean"]}},
  {{"type": "encode", "columns": ["col"], "method": "label"}},
  {{"type": "scale", "columns": ["col"], "method": "standard"}},
  {{"type": "impute", "columns": ["col"], "method": "mean"}},
  {{"type": "calendar", "column": "date_col"}},
  {{"type": "diff", "columns": ["col"], "order": 1}}
]}}

Pick only strategies that make sense for this data. Return 2-5 strategies."""

    def _parse_response(self, content: str) -> List[Dict]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        data = json.loads(text)
        return data.get("strategies", [])
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_feature_engine.py -v`
Expected: 7 PASS

**Step 5: Commit**

```bash
git add auton/tools/data/feature_engine.py tests/test_feature_engine.py
git commit -m "feat: add LLM-driven feature engineering with 7 transform types"
```

---

## Task 2: Optuna Search — Standalone Mode

**Files:**
- Create: `auton/tools/search/optuna_search.py`
- Create: `tests/test_optuna_search.py`

**Step 1: Write the failing test**

```python
# tests/test_optuna_search.py
import importlib.util

import pytest

from pathlib import Path

has_optuna = importlib.util.find_spec("optuna") is not None
has_lightgbm = importlib.util.find_spec("lightgbm") is not None
has_deps = has_optuna and has_lightgbm


@pytest.mark.skipif(not has_deps, reason="optuna/lightgbm not installed")
def test_standalone_classification(tmp_path):
    from auton.tools.search.optuna_search import OptunaSearch

    # Create a small classification dataset
    import pandas as pd
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=200, n_features=10, n_classes=2, random_state=42)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    data_path = tmp_path / "cls.csv"
    df.to_csv(data_path, index=False)

    search = OptunaSearch(mode="standalone")
    result = search.run(data_path=data_path, target="target", task_type="classification", n_trials=5)

    assert result["status"] == "completed"
    assert "best_params" in result
    assert "best_score" in result
    assert result["mode"] == "standalone"
    assert result["n_trials"] <= 5


@pytest.mark.skipif(not has_deps, reason="optuna/lightgbm not installed")
def test_standalone_regression(tmp_path):
    from auton.tools.search.optuna_search import OptunaSearch

    import pandas as pd
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=200, n_features=10, random_state=42)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    data_path = tmp_path / "reg.csv"
    df.to_csv(data_path, index=False)

    search = OptunaSearch(mode="standalone")
    result = search.run(data_path=data_path, target="target", task_type="regression", n_trials=5)

    assert result["status"] == "completed"
    assert result["best_score"] is not None
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_optuna_search.py -v`
Expected: FAIL with ImportError

**Step 3: Write minimal implementation**

```python
# auton/tools/search/optuna_search.py
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


class OptunaSearch:
    """Optuna-based hyperparameter search for LightGBM."""

    def __init__(self, mode: str = "standalone"):
        assert mode in ("standalone", "refine")
        self.mode = mode

    def run(
        self,
        data_path: Path = None,
        target: str = None,
        task_type: str = "classification",
        n_trials: int = 50,
        patience: int = 20,
        seed: int = 42,
        # refine mode params
        predictor_path: Optional[Path] = None,
        best_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        import optuna
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        df = pd.read_csv(data_path)
        X = df.drop(columns=[target])
        y = df[target]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=seed,
            stratify=y if task_type == "classification" else None,
        )

        is_classification = task_type == "classification"
        objective_fn = _make_objective(
            X_train, y_train, X_val, y_val, is_classification, seed,
        )

        study = optuna.create_study(
            direction="maximize" if is_classification else "minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective_fn, n_trials=n_trials)

        best_score = study.best_value
        metric_name = "accuracy" if is_classification else "rmse"

        return {
            "mode": self.mode,
            "best_params": study.best_params,
            "best_score": best_score,
            "metric": metric_name,
            "n_trials": len(study.trials),
            "status": "completed",
        }


def _make_objective(X_train, y_train, X_val, y_val, is_classification, seed):
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, mean_squared_error

    def objective(trial):
        params = {
            "objective": "binary" if is_classification else "regression",
            "metric": "binary_logloss" if is_classification else "rmse",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": seed,
        }

        model = lgb.LGBMClassifier(**params) if is_classification else lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)

        if is_classification:
            preds = model.predict(X_val)
            return accuracy_score(y_val, preds)
        else:
            preds = model.predict(X_val)
            return -mean_squared_error(y_val, preds) ** 0.5  # negative RMSE (maximize)

    return objective
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_optuna_search.py -v`
Expected: 2 PASS

**Step 5: Commit**

```bash
git add auton/tools/search/optuna_search.py tests/test_optuna_search.py
git commit -m "feat: add Optuna search with LightGBM standalone mode"
```

---

## Task 3: IM Module — ChatHandler + WechatAdapter

**Files:**
- Create: `auton/im/__init__.py`
- Create: `auton/im/handler.py`
- Create: `auton/im/wechat_adapter.py`
- Create: `tests/test_im.py`

**Step 1: Write the failing test**

```python
# tests/test_im.py
import asyncio

import pytest

from auton.im.handler import ChatHandler


def test_handler_stores_conversation():
    handler = ChatHandler(max_history=5)
    handler.add_message("user1", "user", "hello")
    handler.add_message("user1", "assistant", "hi there")
    history = handler.get_history("user1")
    assert len(history) == 2
    assert history[0]["content"] == "hello"


def test_handler_max_history():
    handler = ChatHandler(max_history=3)
    for i in range(5):
        handler.add_message("user1", "user", f"msg{i}")
    history = handler.get_history("user1")
    assert len(history) == 3
    assert history[0]["content"] == "msg2"


def test_handler_special_command_status():
    handler = ChatHandler()
    result = handler.handle_special_command("user1", "/status")
    assert "status" in result["type"]


def test_handler_special_command_help():
    handler = ChatHandler()
    result = handler.handle_special_command("user1", "/help")
    assert "help" in result["type"]


def test_handler_unknown_command():
    handler = ChatHandler()
    result = handler.handle_special_command("user1", "/unknown")
    assert result is None


def test_handler_cleanup_expired():
    handler = ChatHandler(timeout_seconds=0)
    handler.add_message("user1", "user", "hello")
    import time
    time.sleep(0.1)
    handler.cleanup_expired()
    assert handler.get_history("user1") == []


def test_adapter_message_conversion():
    from auton.im.wechat_adapter import WechatAdapter
    adapter = WechatAdapter()
    incoming = {"user_id": "wx123", "content": "hello", "type": "text", "timestamp": 1234567890}
    internal = adapter.to_internal(incoming)
    assert internal["user_id"] == "wx123"
    assert internal["content"] == "hello"

    reply = adapter.to_external("wx123", "response text")
    assert reply["user_id"] == "wx123"
    assert reply["content"] == "response text"
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_im.py -v`
Expected: FAIL with ImportError

**Step 3: Write minimal implementation**

```python
# auton/im/__init__.py
from .handler import ChatHandler
from .wechat_adapter import WechatAdapter

__all__ = ["ChatHandler", "WechatAdapter"]
```

```python
# auton/im/handler.py
import time
from collections import defaultdict
from typing import Dict, List, Optional


class ChatHandler:
    def __init__(self, max_history: int = 50, timeout_seconds: int = 1800):
        self.max_history = max_history
        self.timeout_seconds = timeout_seconds
        self._sessions: Dict[str, List[Dict]] = defaultdict(list)
        self._last_active: Dict[str, float] = {}

    def add_message(self, user_id: str, role: str, content: str):
        self._sessions[user_id].append({"role": role, "content": content})
        self._last_active[user_id] = time.time()
        if len(self._sessions[user_id]) > self.max_history:
            self._sessions[user_id] = self._sessions[user_id][-self.max_history:]

    def get_history(self, user_id: str) -> List[Dict]:
        return self._sessions.get(user_id, [])

    def handle_special_command(self, user_id: str, text: str) -> Optional[Dict]:
        if not text.startswith("/"):
            return None
        cmd = text.strip().lower()
        if cmd == "/status":
            return {"type": "status", "message": "No active experiments."}
        elif cmd == "/help":
            return {
                "type": "help",
                "message": "/status - Check experiment status\n/report <id> - Get report\n/stop - Stop current experiment\n/help - Show this help",
            }
        return None

    def cleanup_expired(self):
        now = time.time()
        expired = [
            uid for uid, ts in self._last_active.items()
            if now - ts > self.timeout_seconds
        ]
        for uid in expired:
            self._sessions.pop(uid, None)
            self._last_active.pop(uid, None)
```

```python
# auton/im/wechat_adapter.py
from typing import Dict


class WechatAdapter:
    """Thin adapter between Hermes WeChat messages and AUTONN internal format."""

    def to_internal(self, message: Dict) -> Dict:
        return {
            "user_id": message["user_id"],
            "content": message["content"],
            "type": message.get("type", "text"),
            "timestamp": message.get("timestamp", 0),
        }

    def to_external(self, user_id: str, content: str) -> Dict:
        return {
            "user_id": user_id,
            "content": content,
            "type": "text",
        }
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_im.py -v`
Expected: 7 PASS

**Step 5: Commit**

```bash
git add auton/im/ tests/test_im.py
git commit -m "feat: add IM module with ChatHandler and WechatAdapter"
```

---

## Task 4: Orchestrator Integration — Register New Tools + 7-Step Loop

**Files:**
- Modify: `auton/agents/orchestrator.py`

**Step 1: Write the failing test**

Add to `tests/test_orchestrator.py`:

```python
def test_orchestrator_has_feature_engine_tool(tmp_path):
    orch = _make_orch(tmp_path)
    assert "engineer_features" in orch.tools

def test_orchestrator_has_optuna_tools(tmp_path):
    orch = _make_orch(tmp_path)
    assert "optuna_quick_search" in orch.tools
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_orchestrator.py::test_orchestrator_has_feature_engine_tool tests/test_orchestrator.py::test_orchestrator_has_optuna_tools -v`
Expected: FAIL (tools not registered)

**Step 3: Modify orchestrator.py**

Add imports at top:
```python
from auton.tools.data.feature_engine import FeatureEngineer, apply_strategies
```

Add to `__init__` after `self._register_tools()`:
```python
self.feature_engineer = FeatureEngineer(self.llm)
```

Add tool registrations in `_register_tools()`:
```python
self.tools.register(
    name="engineer_features",
    description="Apply LLM-driven feature engineering to improve model performance.",
    parameters={
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to CSV file"},
            "target": {"type": "string", "description": "Target column"},
            "task_type": {"type": "string", "description": "classification/regression/timeseries"},
        },
        "required": ["data_path", "target", "task_type"],
    },
    func=self._tool_engineer_features,
)
self.tools.register(
    name="optuna_quick_search",
    description="Run a quick Optuna hyperparameter search with LightGBM.",
    parameters={
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to CSV file"},
            "target": {"type": "string", "description": "Target column"},
            "task_type": {"type": "string", "description": "classification/regression"},
            "n_trials": {"type": "integer", "description": "Number of trials", "default": 50},
        },
        "required": ["data_path", "target", "task_type"],
    },
    func=self._tool_optuna_quick_search,
)
```

Add tool implementations:
```python
def _tool_engineer_features(self, data_path: str, target: str, task_type: str) -> Dict:
    return self.feature_engineer.run(
        data_path=Path(data_path), target=target, task_type=task_type,
    )

def _tool_optuna_quick_search(self, data_path: str, target: str, task_type: str, n_trials: int = 50) -> Dict:
    import importlib.util
    if not importlib.util.find_spec("optuna") or not importlib.util.find_spec("lightgbm"):
        return {"error": "optuna/lightgbm not installed. Install with: pip install optuna lightgbm"}
    from auton.tools.search.optuna_search import OptunaSearch
    search = OptunaSearch(mode="standalone")
    return search.run(data_path=Path(data_path), target=target, task_type=task_type, n_trials=n_trials)
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_orchestrator.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add auton/agents/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: register feature_engine and optuna tools in orchestrator"
```

---

## Task 5: CLI — Add `im` Subcommand

**Files:**
- Modify: `auton/cli.py`
- Create: `configs/im.json`

**Step 1: Write the failing test**

Add to `tests/test_cli.py`:
```python
def test_cli_im_subcommand_exists():
    from auton.cli import main
    import sys
    sys.argv = ["auton", "im", "--help"]
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli.py::test_cli_im_subcommand_exists -v`
Expected: FAIL

**Step 3: Add im subcommand to cli.py**

Add after `auto_parser` block in `main()`:
```python
im_parser = subparsers.add_parser("im", help="Start IM (WeChat) integration")
im_parser.add_argument("--adapter", default="hermes", help="IM adapter type")
im_parser.add_argument("--config", default="configs/im.json", help="IM config path")
```

Add handler in the `if/elif` chain:
```python
elif args.command == "im":
    from auton.im import ChatHandler, WechatAdapter
    handler = ChatHandler()
    adapter = WechatAdapter()
    print(f"AUTONN IM mode — adapter={args.adapter}")
    print("Press Ctrl+C to exit")
    try:
        asyncio.get_event_loop().run_forever()
    except KeyboardInterrupt:
        print("\nIM session ended.")
```

Create `configs/im.json`:
```json
{
  "im": {
    "adapter": "hermes",
    "session_timeout_minutes": 30,
    "max_history_length": 50
  }
}
```

**Step 4: Run tests**

Run: `python -m pytest tests/test_cli.py -v`
Expected: ALL PASS

**Step 5: Commit**

```bash
git add auton/cli.py configs/im.json tests/test_cli.py
git commit -m "feat: add IM subcommand to CLI"
```

---

## Task 6: Update pyproject.toml + Final Verification

**Files:**
- Modify: `pyproject.toml`

**Step 1: Add optional dependencies**

```toml
[project.optional-dependencies]
optimize = [
    "optuna>=3.4",
    "lightgbm>=4.0",
]
```

**Step 2: Run full test suite**

Run: `python -m pytest tests/ -q --tb=short`
Expected: ALL PASS or skip (no failures)

**Step 3: Run ruff**

Run: `python -m ruff check auton/ tests/`
Expected: All checks passed

**Step 4: Commit**

```bash
git add pyproject.toml
git commit -m "chore: add optuna/lightgbm optional dependencies"
```

---

## Summary

| Task | New Files | Modified Files | Tests Added |
|------|-----------|----------------|-------------|
| 1. Feature Engineering | `feature_engine.py` | — | 7 tests |
| 2. Optuna Search | `optuna_search.py` | — | 2 tests |
| 3. IM Module | `im/__init__.py`, `handler.py`, `wechat_adapter.py` | — | 7 tests |
| 4. Orchestrator Integration | — | `orchestrator.py` | 2 tests |
| 5. CLI IM subcommand | `configs/im.json` | `cli.py` | 1 test |
| 6. Dependencies | — | `pyproject.toml` | — |

**Total: ~400 lines new code, 19 new tests, 6 commits**
