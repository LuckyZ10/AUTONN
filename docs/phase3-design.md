# AUTONN Phase 3 设计 — 模型优化层 + IM 集成

**日期**: 2026-04-16
**前置**: Phase 1 (核心基础设施 + 时序实验 Agent) + Phase 2 (通用 ML、论文研究、分析报告、auto_research 循环) 已完成

---

## 1. 目标

在 Phase 2 的自动化研究循环基础上，增加两个核心能力：

1. **模型优化层** — LLM 驱动特征工程 + Optuna 触发式超参搜索，显著提升模型效果
2. **微信 IM 集成** — 通过 Hermes-Agent 接入微信，实现人在闭环的 7x24 运行

Dashboard/GPU 监控推迟到后续 Phase。

---

## 2. 架构：增量扩展（方案 A）

在现有结构上新增模块，不重构已有代码。

```
新增文件:
  auton/tools/data/feature_engine.py     # LLM 驱动特征工程
  auton/tools/search/optuna_search.py    # Optuna 搜索封装
  auton/im/__init__.py                   # IM 包入口
  auton/im/wechat_adapter.py             # Hermes 微信薄适配器
  auton/im/handler.py                    # 会话管理 + 上下文

修改文件:
  auton/agents/orchestrator.py           # auto_research() 扩展为 7 步流程 + 新工具注册
  auton/cli.py                           # 新增 im 子命令

新增依赖:
  optuna>=3.4
  lightgbm>=4.0 (Optuna 独立模式用)
```

---

## 3. 特征工程工具

### 文件: `auton/tools/data/feature_engine.py`

### 核心类: `FeatureEngineer`

### 工作流

1. 接收数据画像 (profile) + 目标列 + 任务类型
2. 构造 prompt 给 LLM，让 LLM 返回 JSON 格式的特征工程策略列表
3. 按策略依次执行变换
4. 保存处理后的数据为 `processed.parquet`，返回路径

### LLM 策略格式

```json
{
  "strategies": [
    {"type": "lag", "columns": ["sales"], "lags": [1, 7, 14, 28]},
    {"type": "rolling", "columns": ["sales"], "windows": [7, 14], "funcs": ["mean", "std"]},
    {"type": "encode", "columns": ["category"], "method": "label"},
    {"type": "scale", "columns": ["sales"], "method": "standard"}
  ]
}
```

### 内置变换器

| 类型 | 参数 | 适用任务 | 说明 |
|------|------|---------|------|
| `lag` | `columns`, `lags` | 时序 | 滞后特征 |
| `rolling` | `columns`, `windows`, `funcs` | 时序 | 滚动统计 (mean/std/min/max) |
| `diff` | `columns`, `order` | 时序 | 差分 |
| `encode` | `columns`, `method` (label/onehot) | 分类/回归 | 编码 |
| `scale` | `columns`, `method` (standard/minmax) | 分类/回归 | 缩放 |
| `impute` | `columns`, `method` (forward/mean/median) | 全部 | 缺失值填充 |
| `calendar` | `column` (日期列) | 时序 | 提取年/月/日/星期 |

### 工具注册

- 工具名: `engineer_features`
- 参数: `data_path`, `target`, `task_type`, `profile` (可选，不传则自动 profile)
- 返回: `{"processed_path": "...", "strategies_applied": [...], "shape_before": [...], "shape_after": [...]}`

---

## 4. Optuna 触发式搜索

### 文件: `auton/tools/search/optuna_search.py`

### 核心类: `OptunaSearch`

### 设计原则

- **AutoGluon 永远先跑**，作为性能探测器和参数种子库
- **Optuna 只干两件事**: 1) 基于 AutoGluon 最佳模型的超参做邻域精搜；2) 资源紧张时跳过 AutoGluon 直接轻量级搜索
- **绝不让 Optuna 同时搜多个模型**（那是 AutoGluon 的活）

### 模式 1: 精调模式 (`refine`)

**触发条件**: AutoGluon baseline 跑完后，top-1 与 top-2 分差 < 0.5%

```
输入:
  - AutoGluon predictor 路径
  - best_model 名称
  - processed 数据路径
  - trials=100, patience=20

逻辑:
  1. 从 AutoGluon predictor 提取 best_model 的超参作为种子
  2. 在种子参数邻域定义搜索空间 (±50% 范围)
  3. Optuna TPE 采样, 100 trials, patience=20
  4. 返回最优参数 + 最优分数
```

### 模式 2: 独立快速模式 (`standalone`)

**触发条件**: resource_constrained 场景（用户指定 / 数据量 > 10 万行）

```
输入:
  - 数据路径
  - 目标列
  - 任务类型
  - trials=50, early_stopping=20

逻辑:
  1. 只搜 LightGBM 单模型
  2. 50 trials, early_stopping=20
  3. 快速出结果
```

### 搜索空间 (LightGBM)

```python
LIGHTGBM_SPACE = {
    "num_leaves": (20, 300),
    "learning_rate": (0.01, 0.3, log),
    "n_estimators": (100, 2000),
    "min_child_samples": (5, 100),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.6, 1.0),
}
```

### 返回格式

```json
{
  "mode": "refine",
  "best_params": {"num_leaves": 63, "learning_rate": 0.05, ...},
  "best_score": 0.923,
  "improvement": "+0.8%",
  "n_trials": 47,
  "status": "completed"
}
```

### 工具注册

| 工具名 | 参数 | 说明 |
|--------|------|------|
| `optuna_refine` | `experiment_id`, `trials`, `patience` | 精调模式 |
| `optuna_quick_search` | `data_path`, `target`, `task_type`, `trials` | 独立快速模式 |

---

## 5. Orchestrator 改造

### 修改文件: `auton/agents/orchestrator.py`

### auto_research() 流程 (5 步 → 7 步)

```
Step 1: profile_data()              → 数据画像（不变）
Step 2: ProblemAnalyzer.analyze()   → 检测任务类型（不变）
Step 3: engineer_features()         → 【新】LLM 驱动特征工程
Step 4: run_experiment()            → 用 processed 数据跑 AutoGluon baseline
Step 5: optuna_trigger_check()      → 【新】检查 top-2 gap
Step 6: optuna_refine() 或 skip     → 【新】条件触发 Optuna
Step 7: generate_report()           → 报告增强（含特征工程策略 + Optuna 结果）
```

### 关键改动

- `data_path` 在 Step 3 后更新为 processed 数据路径
- Step 5 的触发阈值: top-1 与 top-2 分差 < 0.005 (0.5%)
- 报告增强: 包含特征工程策略列表、Optuna 搜索结果、性能对比

### chat 模式增强

用户在对话中可以:
- "帮我加一些时序特征" → 调用 `engineer_features`
- "精调一下 LightGBM" → 调用 `optuna_refine`
- "快速搜一下" → 调用 `optuna_quick_search`

---

## 6. 微信 IM 集成

### 新增文件: `auton/im/`

### 架构

```
WeChat 用户消息
     ↓
HermesAgent (微信协议层，只管收发)
     ↓ JSON 回调
WechatAdapter (消息格式转换)
     ↓ 统一消息格式
ChatHandler (会话管理 + 上下文)
     ↓
OrchestratorAgent.chat()
     ↓ 回复文本
WechatAdapter → HermesAgent → WeChat
```

### WechatAdapter (`auton/im/wechat_adapter.py`)

职责极薄:
- 接收 Hermes 消息回调，转为 AUTONN 内部格式 `{user_id, content, type, timestamp}`
- 把 Orchestrator 回复转回 Hermes 发送格式
- **不碰任何业务逻辑**

### ChatHandler (`auton/im/handler.py`)

- 维护 `user_id → conversation_history` 映射 (内存 + 定期落盘)
- 会话超时清理: 30 分钟无消息自动归档
- 特殊指令处理:
  - `/status` → 查询当前实验状态
  - `/report <experiment_id>` → 获取报告路径
  - `/stop` → 终止当前实验
  - `/help` → 显示帮助
- 文件消息: 用户发送 CSV → 保存到 `experiments/uploads/`，注入数据路径到上下文
- 最大历史长度: 50 条消息

### 消息处理

| 接收类型 | 处理方式 |
|---------|---------|
| 文本 | 直接转发 Orchestrator.chat() |
| 文件 (CSV/Excel) | 保存到 uploads/，注入路径到上下文 |
| 图片 | 回复"请发送文本或数据文件" |

### 启动方式

```bash
python -m auton.cli im --adapter hermes --config configs/im.json
```

### 配置 (`configs/im.json`)

```json
{
  "im": {
    "adapter": "hermes",
    "hermes_config": {
      "agent_id": "autonn-bot",
      "llm_api_key": "{{ANTHROPIC_API_KEY}}",
      "llm_base_url": "{{ANTHROPIC_BASE_URL}}"
    },
    "session_timeout_minutes": 30,
    "max_history_length": 50
  }
}
```

### CLI 修改 (`auton/cli.py`)

新增 `im` 子命令:
- `--adapter`: 适配器类型 (hermes)
- `--config`: IM 配置路径
- 启动后进入消息循环，通过 asyncio 与 Orchestrator 交互

---

## 7. 文件映射总览

| 操作 | 文件 | 职责 |
|------|------|------|
| 新增 | `auton/tools/data/feature_engine.py` | LLM 驱动特征工程 |
| 新增 | `auton/tools/search/optuna_search.py` | Optuna 触发式搜索 |
| 新增 | `auton/im/__init__.py` | IM 包入口 |
| 新增 | `auton/im/wechat_adapter.py` | Hermes 微信薄适配器 |
| 新增 | `auton/im/handler.py` | 会话管理 + 上下文 |
| 新增 | `configs/im.json` | IM 配置 |
| 修改 | `auton/agents/orchestrator.py` | auto_research 7 步 + 新工具注册 |
| 修改 | `auton/cli.py` | 新增 im 子命令 |
| 新增 | `tests/test_feature_engine.py` | 特征工程测试 |
| 新增 | `tests/test_optuna_search.py` | Optuna 搜索测试 |
| 新增 | `tests/test_im.py` | IM 集成测试 |

---

## 8. 新增依赖

```toml
[project.optional-dependencies]
optimize = [
    "optuna>=3.4",
    "lightgbm>=4.0",
]
im = [
    "hermes-agent>=0.1",  # 按实际包名调整
]
```

---

## 9. 设计原则

1. **增量扩展**: 不重构已有代码，只新增模块和扩展 Orchestrator
2. **薄 IM 层**: IM 只管消息收发，业务逻辑全在 Orchestrator
3. **触发式分层**: AutoGluon 先跑，Optuna 条件介入，避免无效计算
4. **LLM 驱动特征工程**: 让 LLM 根据数据特征自主决策，不写死规则
5. **工具化**: 所有新功能都注册为工具，chat 模式和 auto 模式都能用
