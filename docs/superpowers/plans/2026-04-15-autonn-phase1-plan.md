# AUTONN Phase 1 实现计划

**目标：** 构建核心基础设施 + 端到端实验 Agent MVP：能够接收时序数据，自动分析，调用 AutoGluon 训练，保存模型和报告。

**架构：** 先建底层（配置、记忆、工具），再搭 Agent（实验 Agent 能独立跑通），最后加编排器（Orchestrator）串成完整流程。本期不接入 IM，用 CLI 交互；研究 Agent 和 Dashboard 放到 Phase 2。

**技术栈：** Python 3.10, pytest, pydantic, Mem0, 智谱 GLM API, AutoGluon, pandas, plotly

---

## 文件映射

| 文件 | 职责 |
|------|------|
| `pyproject.toml` | 项目元数据、依赖、pytest/black 配置 |
| `auton/config/settings.py` | pydantic Settings，管理 API key、路径、GPU 配置 |
| `auton/memory/store.py` | Mem0 封装，支持 Agent 隔离和共享记忆读写 |
| `auton/llm/client.py` | 智谱 GLM HTTP 客户端（非 tool calling 版，先实现基础 chat） |
| `auton/tools/data/profiler.py` | 数据自动探查：维度、类型、缺失、统计、时序频率检测 |
| `auton/tools/search/autogluon_wrapper.py` | AutoGluon 时序预测封装：统一 `fit/predict/evaluate/save` 接口 |
| `auton/agents/experimenter.py` | 实验 Agent：组合 profiling + search + persistence，独立可运行 |
| `auton/agents/orchestrator.py` | 编排 Agent：接收用户请求，调度实验 Agent，返回总结 |
| `auton/cli.py` | CLI 入口：加载数据路径和目标列，启动 Orchestrator |
| `tests/test_config.py` | Settings 加载测试 |
| `tests/test_memory.py` | 记忆隔离和共享测试 |
| `tests/test_profiler.py` | 数据探查测试 |
| `tests/test_autogluon_wrapper.py` | AutoGluon 封装测试（用小数据集） |
| `tests/test_experimenter.py` | 实验 Agent 端到端测试 |

---

## 任务 1：项目初始化与配置

**文件：**
- 创建：`pyproject.toml`
- 创建：`auton/__init__.py`
- 创建：`auton/config/__init__.py`
- 创建：`auton/config/settings.py`
- 创建：`tests/test_config.py`

- [ ] **步骤 1：写 `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "auton"
version = "0.1.0"
description = "Automated data research agent system"
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.0",
    "pydantic-settings>=2.0",
    "pandas>=2.0",
    "numpy>=1.24",
    "plotly>=5.18",
    "mem0ai>=0.1",
    "requests>=2.31",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4",
    "black>=23.0",
    "ruff>=0.1.0",
]
ml = [
    "autogluon.timeseries>=1.1",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]

[tool.black]
line-length = 100
target-version = ['py310']
```

- [ ] **步骤 2：创建包入口文件**

```python
# auton/__init__.py
__version__ = "0.1.0"
```

```python
# auton/config/__init__.py
from .settings import Settings

__all__ = ["Settings"]
```

- [ ] **步骤 3：写失败的测试**

```python
# tests/test_config.py
import os

import pytest

from auton.config import Settings


def test_settings_loads_from_env():
    os.environ["ZHIPU_API_KEY"] = "test-key-123"
    os.environ["EXPERIMENT_DIR"] = "/tmp/auton_experiments"
    settings = Settings()
    assert settings.zhipu_api_key == "test-key-123"
    assert str(settings.experiment_dir) == "/tmp/auton_experiments"
```

- [ ] **步骤 4：运行测试验证失败**

运行：`pytest tests/test_config.py -v`

预期：FAIL `ImportError: cannot import name 'Settings' from 'auton.config'`

- [ ] **步骤 5：写最少实现代码**

```python
# auton/config/settings.py
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    zhipu_api_key: str
    experiment_dir: Path = Path("./experiments")
    gpu_count: int = 1

    class Config:
        env_prefix = ""
        case_sensitive = False
```

- [ ] **步骤 6：运行测试验证通过**

运行：`pytest tests/test_config.py -v`

预期：PASS

- [ ] **步骤 7：Commit**

```bash
git add pyproject.toml auton/ tests/
git commit -m "feat(config): add project setup and pydantic settings"
```

---

## 任务 2：Mem0 记忆层封装

**文件：**
- 创建：`auton/memory/__init__.py`
- 创建：`auton/memory/store.py`
- 创建：`tests/test_memory.py`

- [ ] **步骤 1：写失败的测试**

```python
# tests/test_memory.py
from auton.memory.store import MemoryStore


def test_memory_store_adds_and_searches():
    store = MemoryStore()
    store.add("sales data is daily frequency", agent_id="experimenter")
    results = store.search("what is the data frequency", agent_id="experimenter")
    assert len(results) >= 1


def test_memory_isolation():
    store = MemoryStore()
    store.add("experimenter secret", agent_id="experimenter")
    store.add("researcher secret", agent_id="researcher")
    exp_results = store.search("secret", agent_id="experimenter")
    res_results = store.search("secret", agent_id="researcher")
    exp_texts = [r["memory"] for r in exp_results]
    res_texts = [r["memory"] for r in res_results]
    assert "experimenter secret" in exp_texts
    assert "experimenter secret" not in res_texts
    assert "researcher secret" in res_texts
    assert "researcher secret" not in exp_texts


def test_shared_memory_readable_by_all():
    store = MemoryStore()
    store.add_shared("dataset path is /data/sales.csv")
    exp_results = store.search("dataset path", agent_id="experimenter")
    res_results = store.search("dataset path", agent_id="researcher")
    assert len(exp_results) >= 1
    assert len(res_results) >= 1
```

- [ ] **步骤 2：运行测试验证失败**

运行：`pytest tests/test_memory.py -v`

预期：FAIL `ModuleNotFoundError: No module named 'auton.memory'`

- [ ] **步骤 3：写最少实现代码**

```python
# auton/memory/__init__.py
from .store import MemoryStore

__all__ = ["MemoryStore"]
```

```python
# auton/memory/store.py
from typing import List


try:
    from mem0 import Memory
except ImportError:
    Memory = None


class MemoryStore:
    def __init__(self):
        if Memory is None:
            raise RuntimeError("mem0ai is not installed")
        self._client = Memory()

    def add(self, message: str, agent_id: str):
        self._client.add(message, user_id=agent_id)

    def search(self, query: str, agent_id: str) -> List[dict]:
        result = self._client.search(query, user_id=agent_id)
        return result.get("results", [])

    def add_shared(self, message: str):
        self._client.add(message, user_id="shared", metadata={"scope": "global"})

    def search_shared(self, query: str) -> List[dict]:
        result = self._client.search(query, user_id="shared")
        return result.get("results", [])
```

- [ ] **步骤 4：运行测试验证通过**

先安装依赖：`pip install mem0ai pydantic-settings`

运行：`pytest tests/test_memory.py -v`

预期：可能因 Mem0 初始化需要配置而失败。若失败，修改 `MemoryStore.__init__` 使用内存模式：

```python
self._client = Memory(config={"vector_store": {"provider": "chroma", "config": {"path": "/tmp/auton_mem0"}}})
```

然后重跑直到 PASS。

- [ ] **步骤 5：Commit**

```bash
git add auton/memory/ tests/test_memory.py
git commit -m "feat(memory): add Mem0 wrapper with agent isolation"
```

---

## 任务 3：数据探查工具

**文件：**
- 创建：`auton/tools/__init__.py`
- 创建：`auton/tools/data/__init__.py`
- 创建：`auton/tools/data/profiler.py`
- 创建：`tests/test_profiler.py`
- 创建：`tests/fixtures/sample.csv`（测试用 CSV）

- [ ] **步骤 1：准备测试数据**

```csv
# tests/fixtures/sample.csv
date,sales,category
2024-01-01,100,A
2024-01-02,110,A
2024-01-03,105,A
2024-01-04,120,A
2024-01-05,130,A
2024-01-06,125,A
2024-01-07,140,A
```

- [ ] **步骤 2：写失败的测试**

```python
# tests/test_profiler.py
from pathlib import Path

from auton.tools.data.profiler import profile_data

FIXTURES = Path(__file__).parent / "fixtures"


def test_profile_data_returns_basic_info():
    result = profile_data(FIXTURES / "sample.csv")
    assert result["n_rows"] == 7
    assert result["n_columns"] == 3
    assert "sales" in result["columns"]
    assert result["dtypes"]["sales"] == "int64"


def test_profile_data_detects_missing():
    result = profile_data(FIXTURES / "sample.csv")
    assert result["missing_rates"]["sales"] == 0.0


def test_profile_data_detects_timeseries():
    result = profile_data(FIXTURES / "sample.csv")
    assert result["time_column_candidates"] == ["date"]
    assert result["frequency"] == "D"  # daily
```

- [ ] **步骤 3：运行测试验证失败**

运行：`pytest tests/test_profiler.py -v`

预期：FAIL `ModuleNotFoundError: No module named 'auton.tools'`

- [ ] **步骤 4：写实现代码**

```python
# auton/tools/__init__.py
```

```python
# auton/tools/data/__init__.py
from .profiler import profile_data

__all__ = ["profile_data"]
```

```python
# auton/tools/data/profiler.py
from pathlib import Path
from typing import Dict, List

import pandas as pd


def profile_data(data_path: Path) -> Dict:
    df = pd.read_csv(data_path)
    n_rows, n_columns = df.shape
    columns = list(df.columns)
    dtypes = {col: str(df[col].dtype) for col in columns}
    missing_rates = {col: float(df[col].isnull().mean()) for col in columns}

    time_column_candidates = _detect_time_columns(df)
    frequency = None
    if time_column_candidates:
        freq = _infer_frequency(df, time_column_candidates[0])
        frequency = freq

    numeric_stats = {}
    for col in df.select_dtypes(include=["number"]).columns:
        numeric_stats[col] = {
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
        }

    return {
        "n_rows": n_rows,
        "n_columns": n_columns,
        "columns": columns,
        "dtypes": dtypes,
        "missing_rates": missing_rates,
        "time_column_candidates": time_column_candidates,
        "frequency": frequency,
        "numeric_stats": numeric_stats,
    }


def _detect_time_columns(df: pd.DataFrame) -> List[str]:
    candidates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            candidates.append(col)
        else:
            try:
                pd.to_datetime(df[col])
                candidates.append(col)
            except (ValueError, TypeError):
                pass
    return candidates


def _infer_frequency(df: pd.DataFrame, time_col: str) -> str:
    ts = pd.to_datetime(df[time_col]).sort_values()
    if len(ts) < 3:
        return "unknown"
    inferred = pd.infer_freq(ts)
    return inferred if inferred else "irregular"
```

- [ ] **步骤 5：运行测试验证通过**

运行：`pytest tests/test_profiler.py -v`

预期：PASS

- [ ] **步骤 6：Commit**

```bash
git add auton/tools/ tests/fixtures/ tests/test_profiler.py
git commit -m "feat(tools): add data profiler with time series detection"
```

---

## 任务 4：AutoGluon 搜索封装

**文件：**
- 创建：`auton/tools/search/__init__.py`
- 创建：`auton/tools/search/autogluon_wrapper.py`
- 创建：`tests/test_autogluon_wrapper.py`

- [ ] **步骤 1：安装 AutoGluon**

```bash
pip install "autogluon.timeseries>=1.1"
```

- [ ] **步骤 2：写失败的测试**

```python
# tests/test_autogluon_wrapper.py
from pathlib import Path

from auton.tools.search.autogluon_wrapper import TimeSeriesSearch
from autogluon.timeseries import TimeSeriesDataFrame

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
```

- [ ] **步骤 3：运行测试验证失败**

运行：`pytest tests/test_autogluon_wrapper.py -v`

预期：FAIL `ModuleNotFoundError: No module named 'auton.tools.search'`

- [ ] **步骤 4：写实现代码**

```python
# auton/tools/search/__init__.py
from .autogluon_wrapper import TimeSeriesSearch

__all__ = ["TimeSeriesSearch"]
```

```python
# auton/tools/search/autogluon_wrapper.py
from pathlib import Path
from typing import Dict

import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor


class TimeSeriesSearch:
    def __init__(
        self,
        train_path: Path,
        target: str,
        timestamp: str,
        id_column: str,
        output_dir: Path,
        preset: str = "medium_quality",
        time_limit: int = 300,
        eval_metric: str = "MAPE",
    ):
        self.train_path = Path(train_path)
        self.target = target
        self.timestamp = timestamp
        self.id_column = id_column
        self.output_dir = Path(output_dir)
        self.preset = preset
        self.time_limit = time_limit
        self.eval_metric = eval_metric

    def run(self) -> Dict:
        df = pd.read_csv(self.train_path)
        df[self.timestamp] = pd.to_datetime(df[self.timestamp])

        ts_df = TimeSeriesDataFrame.from_data_frame(
            df,
            id_column=self.id_column,
            timestamp_column=self.timestamp,
            target_column=self.target,
        )

        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(self.output_dir / "model"),
            eval_metric=self.eval_metric,
        )

        predictor.fit(
            ts_df,
            presets=self.preset,
            time_limit=self.time_limit,
        )

        leaderboard = predictor.leaderboard(ts_df, silent=True)
        best_model = predictor.model_best

        return {
            "leaderboard": leaderboard.to_dict(orient="records"),
            "best_model": best_model,
            "output_dir": str(self.output_dir),
        }
```

- [ ] **步骤 5：调整测试以适配实际行为**

由于 sample.csv 只有 7 行，AutoGluon 可能无法直接训练。需要调整 fixture 或测试参数。如果测试因数据太少失败，改用 `prediction_length=1` 已经设置了。若仍失败，修改 `sample.csv` 增加到至少 30 行：

```python
# 在 tests/fixtures/ 中生成更长的 CSV（用脚本生成）
import pandas as pd
import numpy as np

dates = pd.date_range("2024-01-01", periods=30, freq="D")
df = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.arange(30) + np.random.randint(-5, 5, 30),
    "category": "A",
})
df.to_csv("tests/fixtures/sample.csv", index=False)
```

- [ ] **步骤 6：运行测试直到通过**

运行：`pytest tests/test_autogluon_wrapper.py -v`

预期：PASS

- [ ] **步骤 7：Commit**

```bash
git add auton/tools/search/ tests/test_autogluon_wrapper.py
git commit -m "feat(search): add AutoGluon time series wrapper"
```

---

## 任务 5：实验 Agent

**文件：**
- 创建：`auton/agents/__init__.py`
- 创建：`auton/agents/experimenter.py`
- 创建：`tests/test_experimenter.py`

- [ ] **步骤 1：写失败的测试**

```python
# tests/test_experimenter.py
from pathlib import Path

from auton.agents.experimenter import ExperimenterAgent
from auton.memory.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures"


def test_experimenter_runs_full_pipeline(tmp_path):
    memory = MemoryStore()
    agent = ExperimenterAgent(
        memory=memory,
        experiment_id="exp_test_001",
        output_dir=tmp_path,
    )
    result = agent.run(
        data_path=FIXTURES / "sample.csv",
        target="sales",
        timestamp="date",
        id_column="category",
        preset="fast_training",
        time_limit=30,
    )
    assert result["status"] == "success"
    assert "profile" in result
    assert "search_result" in result
    assert (tmp_path / "exp_test_001" / "models" / "model").exists()
```

- [ ] **步骤 2：运行测试验证失败**

运行：`pytest tests/test_experimenter.py -v`

预期：FAIL `ModuleNotFoundError: No module named 'auton.agents'`

- [ ] **步骤 3：写实现代码**

```python
# auton/agents/__init__.py
from .experimenter import ExperimenterAgent

__all__ = ["ExperimenterAgent"]
```

```python
# auton/agents/experimenter.py
from pathlib import Path
from typing import Dict

from auton.memory.store import MemoryStore
from auton.tools.data.profiler import profile_data
from auton.tools.search.autogluon_wrapper import TimeSeriesSearch


class ExperimenterAgent:
    def __init__(
        self,
        memory: MemoryStore,
        experiment_id: str,
        output_dir: Path,
    ):
        self.memory = memory
        self.experiment_id = experiment_id
        self.output_dir = Path(output_dir) / experiment_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        data_path: Path,
        target: str,
        timestamp: str,
        id_column: str,
        preset: str = "medium_quality",
        time_limit: int = 300,
    ) -> Dict:
        # 1. profile data
        profile = profile_data(data_path)
        self.memory.add(
            f"Profile for {self.experiment_id}: {profile['n_rows']} rows, "
            f"freq={profile.get('frequency')}, target={target}",
            agent_id="experimenter",
        )

        # 2. copy raw data
        raw_path = self.output_dir / "data" / "raw.parquet"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd
        pd.read_csv(data_path).to_parquet(raw_path, index=False)

        # 3. run search
        model_dir = self.output_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        search = TimeSeriesSearch(
            train_path=data_path,
            target=target,
            timestamp=timestamp,
            id_column=id_column,
            output_dir=model_dir,
            preset=preset,
            time_limit=time_limit,
        )
        search_result = search.run()

        self.memory.add(
            f"Search complete for {self.experiment_id}. Best model: {search_result['best_model']}",
            agent_id="experimenter",
        )

        return {
            "status": "success",
            "experiment_id": self.experiment_id,
            "profile": profile,
            "search_result": search_result,
            "output_dir": str(self.output_dir),
        }
```

- [ ] **步骤 4：运行测试验证通过**

运行：`pytest tests/test_experimenter.py -v`

预期：PASS

- [ ] **步骤 5：Commit**

```bash
git add auton/agents/ tests/test_experimenter.py
git commit -m "feat(agent): add ExperimenterAgent with profiling and search pipeline"
```

---

## 任务 6：编排 Agent + CLI

**文件：**
- 创建：`auton/agents/orchestrator.py`
- 创建：`auton/cli.py`
- 创建：`tests/test_orchestrator.py`

- [ ] **步骤 1：写失败的测试**

```python
# tests/test_orchestrator.py
from pathlib import Path

from auton.agents.orchestrator import OrchestratorAgent
from auton.memory.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures"


def test_orchestrator_runs_experiment(tmp_path):
    memory = MemoryStore()
    orch = OrchestratorAgent(memory=memory, output_dir=tmp_path)
    result = orch.run_experiment(
        data_path=FIXTURES / "sample.csv",
        target="sales",
        timestamp="date",
        id_column="category",
        preset="fast_training",
        time_limit=30,
    )
    assert result["status"] == "success"
    assert "experiment_id" in result
```

- [ ] **步骤 2：运行测试验证失败**

运行：`pytest tests/test_orchestrator.py -v`

预期：FAIL `ModuleNotFoundError: cannot import name 'OrchestratorAgent'`

- [ ] **步骤 3：写实现代码**

```python
# auton/agents/orchestrator.py
import uuid
from pathlib import Path
from typing import Dict

from auton.agents.experimenter import ExperimenterAgent
from auton.memory.store import MemoryStore


class OrchestratorAgent:
    def __init__(self, memory: MemoryStore, output_dir: Path):
        self.memory = memory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_experiment(
        self,
        data_path: Path,
        target: str,
        timestamp: str,
        id_column: str,
        preset: str = "medium_quality",
        time_limit: int = 300,
    ) -> Dict:
        experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
        self.memory.add(
            f"Orchestrator starting experiment {experiment_id} with data={data_path}, target={target}",
            agent_id="orchestrator",
        )

        experimenter = ExperimenterAgent(
            memory=self.memory,
            experiment_id=experiment_id,
            output_dir=self.output_dir,
        )
        result = experimenter.run(
            data_path=data_path,
            target=target,
            timestamp=timestamp,
            id_column=id_column,
            preset=preset,
            time_limit=time_limit,
        )

        self.memory.add(
            f"Orchestrator completed experiment {experiment_id}. Best model: {result['search_result']['best_model']}",
            agent_id="orchestrator",
        )
        return result
```

```python
# auton/cli.py
import argparse
import os
from pathlib import Path

from auton.agents.orchestrator import OrchestratorAgent
from auton.config import Settings
from auton.memory.store import MemoryStore


def main():
    parser = argparse.ArgumentParser(description="AUTONN - Automated Data Research Agent")
    parser.add_argument("--data", required=True, help="Path to CSV data file")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--timestamp", required=True, help="Timestamp column name")
    parser.add_argument("--id-column", default="id", help="ID column name")
    parser.add_argument("--preset", default="medium_quality", help="AutoGluon preset")
    parser.add_argument("--time-limit", type=int, default=300, help="Time limit per model in seconds")
    parser.add_argument("--output-dir", default="./experiments", help="Output directory")
    args = parser.parse_args()

    settings = Settings()
    memory = MemoryStore()
    orchestrator = OrchestratorAgent(
        memory=memory,
        output_dir=Path(args.output_dir),
    )
    result = orchestrator.run_experiment(
        data_path=Path(args.data),
        target=args.target,
        timestamp=args.timestamp,
        id_column=args.id_column,
        preset=args.preset,
        time_limit=args.time_limit,
    )
    print(f"Experiment completed: {result['experiment_id']}")
    print(f"Best model: {result['search_result']['best_model']}")
    print(f"Output: {result['output_dir']}")


if __name__ == "__main__":
    main()
```

- [ ] **步骤 4：运行测试验证通过**

运行：`pytest tests/test_orchestrator.py -v`

预期：PASS

- [ ] **步骤 5：手动验证 CLI**

```bash
python -m auton.cli \
  --data tests/fixtures/sample.csv \
  --target sales \
  --timestamp date \
  --id-column category \
  --preset fast_training \
  --time-limit 30
```

预期：正常执行，输出 experiment_id 和 best_model。

- [ ] **步骤 6：Commit**

```bash
git add auton/agents/orchestrator.py auton/cli.py tests/test_orchestrator.py
git commit -m "feat(cli): add OrchestratorAgent and CLI entry point"
```

---

## 自审

### 规格覆盖检查

| 规格需求 | 对应任务 |
|---------|---------|
| 配置管理 (pydantic Settings) | 任务 1 |
| Mem0 记忆隔离 | 任务 2 |
| 数据自动探查 | 任务 3 |
| AutoGluon 搜索封装 | 任务 4 |
| 实验 Agent | 任务 5 |
| 编排 Agent | 任务 6 |
| CLI 交互 | 任务 6 |

**缺口**：
- 智谱 GLM 客户端：Phase 1 未实现（实验 Agent 目前不依赖 LLM，纯工具链），将在 Phase 2 引入 LLM 驱动时补充。
- Dashboard：Phase 2。
- 研究 Agent（论文搜索）：Phase 2。
- 报告生成：Phase 2。

这是有意的：Phase 1 聚焦"底层工具链 + 端到端可运行"。

### 占位符扫描

- 无 "TBD"/"TODO"
- 每步都有实际代码和可执行命令
- 所有类型和函数在任务中均已定义

### 一致性检查

- `MemoryStore` 签名在各任务中一致
- `ExperimenterAgent` 构造参数和调用方式一致
- 文件路径统一使用 `pathlib.Path`

---

## 执行选择

**计划写完并保存到 `docs/superpowers/plans/2026-04-15-autonn-phase1-plan.md`。**

两种执行选项：

1. **子 Agent 驱动（推荐）**：我为每个任务 dispatch 新的 subagent，任务间审查，快速迭代
2. **顺序执行**：在本 session 按批次执行任务，有审查检查点

**选择哪种？**
