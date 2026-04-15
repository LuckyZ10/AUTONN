# AUTONN: 自动化数据研究与模型探索 Agent 系统

**设计日期**: 2026-04-15  
**作者**: 用户与 OpenCode  
**版本**: v1.0

---

## 1. 项目背景与目标

### 1.1 背景
构建一个基于本地 GPU（RTX 4080S）的自动化数据研究系统，能够接收通用时序数据和研究目标，通过 LLM Agent 自主驱动数据探索、预处理、模型搜索、论文研究和结果分析，实现 7×24 不间断的自动化研究循环。

### 1.2 核心目标
- **完全自主**：用户给出数据+目标后，Agent 自主规划并执行
- **人在闭环**：用户可随时通过 IM 与 Agent 交互，基于中间结果反馈调整方向
- **ML+DL 全覆盖**：内置模型池覆盖传统 ML 和深度学习方法，同时支持通过论文研究动态扩展新模型
- **记忆隔离**：多 Agent 各自拥有隔离的永久记忆，互不串扰
- **不写死**：所有模块（模型池、特征工程、可视化、报告模板）均可动态扩展

---

## 2. 架构设计

### 2.1 高层架构

```
                    [用户] ←→ IM (微信/钉钉/飞书)
                                ↕
                    ┌────────────────────────┐
                    │  主 Agent (Orchestrator)│
                    │  · 对话管理              │
                    │  · 任务拆解与调度         │
                    │  · 结果汇总与用户反馈      │
                    └───────────┬────────────┘
                                ↕ 任务分发
        ┌───────────────────────┼───────────────────────┐
        ↓                       ↓                       ↓
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│  研究 Agent    │     │  实验 Agent    │     │  分析 Agent    │
│  (Researcher)  │     │ (Experimenter) │     │   (Analyst)    │
│  · 论文搜索     │     │  · 数据探查     │     │  · 结果评估     │
│  · 模型发现     │     │  · 清洗/特征    │     │  · 可视化      │
│  · 代码适配     │     │  · 模型训练     │     │  · 报告生成     │
│  · 可行性评估   │     │  · 超参搜索     │     │  · 洞察提取     │
└───────┬───────┘     └───────┬───────┘     └───────┬───────┘
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                ↕
                    ┌────────────────────────┐
                    │      Mem0 记忆层         │
                    │  · 各 Agent 隔离记忆      │
                    │  · 共享只读记忆           │
                    │  · 永久存储 (本地 SQLite)  │
                    └────────────────────────┘
                                ↕
        ┌───────────────────────┼───────────────────────┐
        ↓                       ↓                       ↓
  ┌─────────────┐        ┌─────────────┐        ┌─────────────┐
  │  AutoGluon  │        │   Optuna    │        │ Streamlit   │
  │  引擎封装    │        │  细粒度搜索  │        │  Dashboard  │
  └─────────────┘        └─────────────┘        └─────────────┘
```

### 2.2 数据流

1. **任务理解**：用户通过 IM 发送数据和目标描述
2. **主 Agent 调度**：拆解任务，调用实验 Agent 跑基线
3. **实验反馈**：实验 Agent 返回数据画像和基线模型结果
4. **分析评估**：分析 Agent 评估基线效果，指出问题
5. **动态研究**：若效果不佳，主 Agent 调度研究 Agent 搜索新论文/模型
6. **模型扩展**：研究 Agent 通过网络搜索发现新模型，动态适配到系统
7. **迭代实验**：实验 Agent 集成新模型并训练
8. **人在闭环**：主 Agent 向用户汇报，用户决定继续迭代或保存结果
9. **持久化**：保存最佳模型、完整配置和自动生成报告

---

## 3. 核心模块设计

### 3.1 Agent 层

#### 主 Agent (Orchestrator)
- **职责**：唯一与用户直接交互的 Agent，负责对话管理、任务拆解、子 Agent 调度、结果整合
- **记忆**：存储用户偏好、任务历史、反馈模式
- **输出**：向用户发送实验进度、结果摘要、下一步建议

#### 研究 Agent (Researcher)
- **职责**：
  - 通过 arXiv / Semantic Scholar API 搜索相关论文
  - 发现适合当前任务的新模型（如 PatchTST、iTransformer、TimeMixer）
  - 评估新模型在当前数据上的可行性和实现难度
  - 从开源仓库（GitHub/PyPI）拉取代码并适配到 AUTONN 的统一接口
- **记忆**：存储已搜索的论文、可用模型库、适配记录、失败教训
- **工具**：
  - `search_papers(query, top_k)`
  - `search_models(task_type, data_type)`
  - `evaluate_model_feasibility(model_name, data_profile)`
  - `adapt_new_model(model_name, source_url)`

#### 实验 Agent (Experimenter)
- **职责**：
  - 数据自动探查（类型、统计、缺失、异常、时序特征）
  - 数据清洗和特征工程（按 LLM 制定的策略执行）
  - 调用 AutoGluon 或 Optuna 进行模型训练和超参搜索
  - 串行执行实验，GPU 跑满
- **记忆**：存储数据特征、有效的预处理策略、模型性能记录、特征工程组合
- **工具**：
  - `profile_data(data_path)`
  - `clean_data(strategy)`
  - `engineer_features(specs)`
  - `run_search(config)`
  - `run_ensemble(top_k, method)`

#### 分析 Agent (Analyst)
- **职责**：
  - 评估模型结果（指标、残差、特征重要性）
  - 生成对比图表和可视化
  - 生成 HTML 实验报告
  - 提取洞察并提出改进建议
- **记忆**：存储历史评估标准、可视化模板、报告模板、用户偏好的指标
- **工具**：
  - `evaluate_model(experiment_id, model_name)`
  - `compare_experiments(experiment_ids)`
  - `generate_report(experiment_id, format="html")`

### 3.2 记忆系统设计

**基于 Mem0 实现**，分为三层：

| 层级 | 说明 | 存储内容 |
|------|------|---------|
| **Agent 私有记忆** | 每个 Agent 独立的 `user_id`，完全隔离 | 各自的专业知识和历史记录 |
| **共享记忆** | 通过 `metadata.scope="global"` 标记，所有 Agent 可读 | 数据集信息、当前实验 ID、全局配置、项目上下文 |
| **程序记忆** | 从成功经验中提取的可复用模式 | "对日频销售数据，差分+Chronos 效果好" |

**隔离示例**：
```python
from mem0 import Memory

m = Memory()

# 主 Agent 记忆
m.add("用户偏好用 MAPE 评估时序模型", user_id="orchestrator")

# 研究 Agent 记忆
m.add("PatchTST 在多变量的日频数据上表现优异", user_id="researcher")

# 共享记忆
m.add("当前数据集: sales.csv, 日频, 3个品类", user_id="shared", metadata={"scope": "global"})
```

### 3.3 工具集定义

所有工具注册到统一的 `tool_registry.py`，通过智谱 GLM 的 tool calling 调用。

#### 数据探查
- `profile_data(data_path)` → 数据画像
- `detect_timeseries_features(data_path, time_col)` → 时序特征检测

#### 数据处理
- `clean_data(data_path, strategy)` → 清洗
- `engineer_features(data_path, specs)` → 特征工程
- `split_data(data_path, method, params)` → 数据划分
- `transform_features(data_path, transforms)` → 变换

#### 模型搜索
- `run_search(experiment_id, config)` → 启动 AutoGluon 搜索
- `run_ensemble(experiment_id, top_k, method)` → 集成学习

#### 结果分析
- `evaluate_model(experiment_id, model_name)` → 单模型评估
- `compare_experiments(experiment_ids)` → 多实验对比
- `generate_report(experiment_id, format)` → 报告生成

#### 网络研究
- `search_papers(query, top_k)` → 论文搜索
- `search_models(task_type, data_type)` → 模型发现
- `evaluate_model_feasibility(model_name, data_profile)` → 可行性评估
- `adapt_new_model(model_name, source_url)` → 动态适配

### 3.4 模型池设计

**内置模型（非写死，可配置关闭）**：
```yaml
ml_models:
  - LightGBM
  - XGBoost
  - CatBoost
  - RandomForest
  - ExtraTrees

dl_models:
  - Chronos
  - TFT
  - DeepAR
  - LSTM
  - Transformer
```

**动态扩展机制**：
1. 研究 Agent 发现新模型
2. 从 PyPI / GitHub 拉取实现
3. 通过 `model_adapter.py` 适配到统一接口（fit/predict/evaluate）
4. 注册到临时模型池，供 `run_search()` 调用
5. 若效果好，永久加入配置

### 3.5 监控与持久化

#### Dashboard (Streamlit)
- 实验列表与状态
- GPU 实时监控（显存、温度、利用率）
- 模型性能对比图表
- 当前训练进度

#### 输出目录结构
```
experiments/
└── {experiment_id}/
    ├── config.yaml              # 完整可复现配置
    ├── data/
    │   ├── raw.parquet
    │   └── processed.parquet
    ├── models/
    │   ├── best_model/
    │   └── model_registry.json
    ├── reports/
    │   ├── report.html
    │   └── figures/
    └── logs/
        ├── agent_conversation.jsonl
        └── experiment_log.jsonl
```

---

## 4. 交互流程示例

```
[用户] 我有一份销售数据，想预测下个月销量
    ↓
[主Agent] → 调用 experiment_agent.profile_data()
        → "数据有 12 个月日频记录，3 个品类，缺失率 3%。目标列是 'sales' 吗？"
    ↓
[用户] 对，按品类分别预测
    ↓
[主Agent] "建议按品类分别建模，缺失值用前向填充。开始跑基线？"
    ↓
[用户] 可以
    ↓
[主Agent] → 调度实验 Agent
        → clean → engineer → run_search(LightGBM, XGBoost, Chronos)
    ↓
[实验Agent] 返回结果: LightGBM MAPE=8.2%, XGBoost=7.5%, Chronos=6.1%
    ↓
[分析Agent] "Chronos 最好，但仍有季节性残差。建议：
             1. 添加滞后特征后重跑 LightGBM
             2. 尝试时序 Transformer 变体"
    ↓
[主Agent] 向用户展示对比图和建议
    ↓
[用户] 试试方案 2
    ↓
[主Agent] → 调度研究 Agent 搜索"时序 Transformer 最新模型"
    ↓
[研究Agent] "找到 PatchTST (2023)，适合多变量的日频数据"
    ↓
[主Agent] 向用户确认
    ↓
[用户] 集成试试
    ↓
[主Agent] → 调度实验 Agent 通过 adapter 集成 PatchTST 并训练
    ↓
[实验Agent] "PatchTST MAPE=5.3%，比基线提升 43%"
    ↓
[用户] 可以了，保存模型和报告
    ↓
[主Agent] → 保存模型、配置、生成 HTML 报告 → 发送链接
```

---

## 5. 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| IM 集成 | OpenClaw / Hermes-Agent | 已有基础设施 |
| LLM | 智谱 GLM (tool calling) | 云端，中文支持好 |
| Agent 框架 | 自研轻量框架 | 不引入 LangChain 等重框架 |
| 记忆层 | Mem0 (开源版) | 永久记忆 + Agent 隔离 |
| AutoML | AutoGluon | 覆盖 ML+DL+时序，GPU 支持好 |
| 超参优化 | Optuna | 补充细粒度搜索 |
| 论文搜索 | arXiv API + Semantic Scholar | 免费开源 |
| 数据处理 | pandas, numpy, scipy | 标准栈 |
| DL 框架 | PyTorch | AutoGluon 和主流模型基础 |
| Dashboard | Streamlit | 轻量实时 |
| 报告 | Jinja2 + Plotly → HTML | 模板可扩展 |
| 持久化 | SQLite + 文件系统 | 简单可靠 |
| 配置 | YAML + pydantic | 类型安全 |

---

## 6. 目录结构

```
AUTONN/
├── auton/
│   ├── agents/
│   │   ├── base.py
│   │   ├── orchestrator.py
│   │   ├── researcher.py
│   │   ├── experimenter.py
│   │   └── analyst.py
│   ├── llm/
│   │   ├── client.py          # 智谱 GLM 客户端
│   │   ├── prompts/           # 各 Agent 系统提示词
│   │   └── tool_registry.py   # 工具注册中心
│   ├── memory/
│   │   ├── store.py           # Mem0 封装
│   │   ├── isolation.py       # 隔离管理
│   │   └── shared.py          # 共享记忆
│   ├── tools/
│   │   ├── data/              # 数据处理工具
│   │   ├── search/            # AutoGluon/Optuna 封装
│   │   ├── research/          # 论文/模型研究工具
│   │   ├── analysis/          # 分析/可视化工具
│   │   └── persistence/       # 持久化工具
│   ├── monitor/
│   │   ├── dashboard.py
│   │   ├── gpu_monitor.py
│   │   └── tracker.py
│   ├── config/
│   │   ├── settings.py
│   │   └── default.yaml
│   └── utils/
├── experiments/               # 实验输出 (gitignored)
├── tests/
├── pyproject.toml
└── README.md
```

---

## 7. 设计原则

1. **一切可扩展**：模型池、特征工程、报告模板均通过配置和代码动态扩展
2. **Agent 隔离**：每个 Agent 有独立的记忆空间，避免串扰
3. **永久记忆**：所有有价值的信息通过 Mem0 持久化，跨会话可用
4. **人在闭环**：用户始终掌握最终决策权，Agent 每步汇报
5. **不写死**：内置模块只是起点，系统整体面向动态演进
6. **可复现**：每次实验保存完整配置、数据快照和随机种子

---

## 8. 风险与后续迭代

| 风险 | 缓解措施 |
|------|---------|
| 动态适配新模型代码可能存在兼容性问题 | 沙箱运行 + 单元测试 + 回滚机制 |
| LLM tool calling 不可靠 | 增加参数校验 + 失败重试 + 人工介入 |
| GPU 资源耗尽 | 串行执行 + 显存监控 + 模型体积限制 |
| 记忆膨胀 | 定期摘要 + 重要性评分 + 自动清理 |

---

## 9. 下一步

本设计文档确认后，将进入实现阶段（调用 `superpowers-writing-plans` 技能制定详细开发计划）。
