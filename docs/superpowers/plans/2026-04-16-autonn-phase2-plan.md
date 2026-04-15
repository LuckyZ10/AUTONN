# AUTONN Phase 2 实现计划 — "7x24 自动研究机器"

**日期**: 2026-04-16
**目标**: 把 Phase 1 的时序预测骨架扩展为完整的自动化研究系统，支持通用 ML/DL、论文研究、分析报告，能跑真实数据。

---

## 前置：Bug 修复

### Bug 1: 同步阻塞异步事件循环
- **文件**: `auton/agents/orchestrator.py`
- **问题**: `_tool_run_experiment()` 是同步方法（含 AutoGluon 训练），被 `call_async()` 调用会阻塞事件循环
- **修复**: 用 `asyncio.to_thread()` 包裹同步调用

### Bug 2: `agents/__init__.py` 导出不全
- **文件**: `auton/agents/__init__.py`
- **问题**: 只导出 ExperimenterAgent，OrchestratorAgent 未导出
- **修复**: 补充导出

### Bug 3: Settings 缺少 `.env` 支持
- **文件**: `auton/config/settings.py`
- **问题**: 没有 `env_file` 配置
- **修复**: 添加 `env_file=".env"` + 创建 `.env.example`

### Bug 4: `test_cli.py` 因 OpenAI key 失败
- **文件**: `tests/test_cli.py`
- **问题**: 依赖真实 API key
- **修复**: mock 掉 LLM 调用

---

## Task 1: 通用 ML 搜索器（Tabular）

**文件**:
- 创建: `auton/tools/search/tabular_search.py`
- 创建: `tests/test_tabular_search.py`
- 下载测试数据: `tests/fixtures/iris.csv`, `tests/fixtures/housing.csv`

**内容**: 用 AutoGluon TabularPredictor 封装通用分类/回归搜索

```python
class TabularSearch:
    def __init__(self, train_path, target, output_dir, preset, time_limit, problem_type="auto"):
        ...
    def run(self) -> Dict:
        # AutoGluon TabularPredictor
        # 自动检测分类 vs 回归
        # 返回 leaderboard + best_model
```

---

## Task 2: 智能问题分析器

**文件**:
- 创建: `auton/tools/data/problem_analyzer.py`
- 创建: `tests/test_problem_analyzer.py`

**内容**: 基于数据画像自动识别问题类型

```python
class ProblemAnalyzer:
    def analyze(self, profile: Dict, target: str) -> Dict:
        # 检测: 分类 / 回归 / 时序预测 / 聚类 / 异常检测
        # 推荐: 模型类型、评估指标、数据划分策略
        # 返回: {"task_type": "classification", "metric": "accuracy", "suggested_models": [...]}
```

---

## Task 3: Researcher Agent（论文搜索）

**文件**:
- 创建: `auton/agents/researcher.py`
- 创建: `auton/tools/research/arxiv_search.py`
- 创建: `auton/tools/research/__init__.py`
- 创建: `tests/test_researcher.py`

**内容**:
- arXiv API 论文搜索
- Semantic Scholar API 搜索
- 模型可行性评估
- 关键发现摘要

```python
class ResearcherAgent:
    async def search_papers(self, query: str, top_k: int = 10) -> List[Dict]:
        # 搜索 arXiv + Semantic Scholar
    async def evaluate_feasibility(self, model_name: str, data_profile: Dict) -> Dict:
        # 评估模型在当前数据上的可行性
    async def summarize_findings(self, papers: List[Dict]) -> str:
        # LLM 摘要关键发现
```

---

## Task 4: Analyst Agent（分析报告）

**文件**:
- 创建: `auton/agents/analyst.py`
- 创建: `auton/tools/analysis/evaluator.py`
- 创建: `auton/tools/analysis/report_generator.py`
- 创建: `auton/tools/analysis/__init__.py`
- 创建: `tests/test_analyst.py`

**内容**:
- 模型评估（指标、混淆矩阵、特征重要性）
- 实验对比
- HTML 报告生成（Plotly 图表 + Jinja2 模板）

```python
class AnalystAgent:
    def evaluate_model(self, experiment_id: str) -> Dict:
        # 加载模型、计算指标
    def compare_experiments(self, experiment_ids: List[str]) -> Dict:
        # 对比多个实验
    def generate_report(self, experiment_id: str, format="html") -> Path:
        # 生成 HTML 报告
```

---

## Task 5: Orchestrator 重构（多 Agent 协调）

**文件**:
- 修改: `auton/agents/orchestrator.py`

**内容**:
- 整合 ProblemAnalyzer 自动识别任务类型
- 根据任务类型调度 Experimenter（时序/表格）
- 效果不佳时调度 Researcher 搜索新模型
- 实验完成后调度 Analyst 生成报告
- 完整的自动迭代循环

```python
class OrchestratorAgent:
    async def auto_research(self, data_path, target, max_iterations=3):
        # 1. profile → analyze → 识别问题
        # 2. run baseline experiment
        # 3. evaluate → 如果不够好 → researcher search
        # 4. integrate new model → re-run
        # 5. generate report
```

---

## Task 6: 下载公用测试数据集

**内容**: 下载多个公开数据集验证全流程

| 数据集 | 类型 | 用途 |
|--------|------|------|
| Iris (150行) | 分类 | 基础分类验证 |
| Boston Housing (506行) | 回归 | 基础回归验证 |
| Air Passengers (144行) | 时序 | 时序预测验证 |
| Wine Quality (6497行) | 分类/回归 | 中等规模验证 |
| Titanic (891行) | 分类（含缺失值）| 缺失值处理验证 |

---

## Task 7: 全量集成测试

**文件**:
- 创建: `tests/test_integration.py`

**内容**:
- 分类端到端（Iris）
- 回归端到端（Housing）
- 时序端到端（Air Passengers）
- 自动问题识别测试
- 完整 auto_research 循环测试

---

## 执行顺序

```
Bug修复 (30min)
  → Task 1: 通用ML (45min)
  → Task 2: 问题分析器 (30min)
  → Task 6: 下载测试数据 (15min, 可并行)
  → Task 3: Researcher Agent (45min)
  → Task 4: Analyst Agent (45min)
  → Task 5: Orchestrator 重构 (60min)
  → Task 7: 集成测试 (30min)
```

每个 Task 完成后：审查 → 跑测试 → commit → push
