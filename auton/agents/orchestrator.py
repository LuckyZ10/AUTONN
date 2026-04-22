import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from auton.agents.analyst import AnalystAgent
from auton.agents.researcher import ResearcherAgent
from auton.llm.client import LLMClient
from auton.llm.tool_registry import ToolRegistry
from auton.memory.store import MemoryStore
from auton.tools.data.feature_engine import FeatureEngineer
from auton.tools.data.problem_analyzer import ProblemAnalyzer
from auton.tools.data.profiler import profile_data
from auton.tools.search.autogluon_wrapper import TimeSeriesSearch
from auton.tools.search.tabular_search import TabularSearch

_SYSTEM_PROMPT = """You are AUTONN, an expert automated ML/DL research assistant. Your goal is to help users explore their data and find the best predictive models through an automated research loop.

Available capabilities:
- Data profiling and automatic problem type detection
- Automated ML (classification, regression) via AutoGluon Tabular
- Automated time series forecasting via AutoGluon TimeSeries
- Research papers search via arXiv
- Model evaluation and comparison
- HTML report generation

Always think step by step and use tools when available."""


class OrchestratorAgent:
    def __init__(
        self,
        memory: MemoryStore,
        output_dir: Path,
        llm_client: Optional[Any] = None,
    ):
        self.memory = memory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm_client or LLMClient()
        self.tools = ToolRegistry()
        self.problem_analyzer = ProblemAnalyzer()
        self.researcher = ResearcherAgent(memory=memory)
        self.analyst = AnalystAgent(memory=memory)
        self.last_experiment_id: Optional[str] = None
        self._register_tools()
        self.feature_engineer = FeatureEngineer(self.llm)

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def _register_tools(self):
        self.tools.register(
            name="profile_data",
            description="Analyze a CSV file and return data statistics, types, missing values, and time-series detection.",
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {"type": "string", "description": "Path to CSV file"},
                },
                "required": ["data_path"],
            },
            func=self._tool_profile_data,
        )
        self.tools.register(
            name="detect_problem",
            description="Detect the ML problem type (classification/regression/timeseries/clustering) from data and target.",
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {"type": "string", "description": "Path to CSV file"},
                    "target": {"type": "string", "description": "Target column name"},
                },
                "required": ["data_path", "target"],
            },
            func=self._tool_detect_problem,
        )
        self.tools.register(
            name="run_experiment",
            description="Run an automated ML experiment (classification, regression, or time series).",
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {"type": "string", "description": "Path to CSV file"},
                    "target": {"type": "string", "description": "Target column"},
                    "timestamp": {"type": "string", "description": "Timestamp column (for time series)"},
                    "id_column": {"type": "string", "description": "Series ID column", "default": "id"},
                    "task_type": {"type": "string", "description": "classification/regression/timeseries/auto", "default": "auto"},
                    "preset": {"type": "string", "description": "Quality preset", "default": "medium_quality"},
                    "time_limit": {"type": "integer", "description": "Time limit in seconds", "default": 300},
                },
                "required": ["data_path", "target"],
            },
            func=self._tool_run_experiment,
        )
        self.tools.register(
            name="search_papers",
            description="Search arXiv for relevant research papers.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Max papers to return", "default": 5},
                },
                "required": ["query"],
            },
            func=self._tool_search_papers,
        )
        self.tools.register(
            name="suggest_models",
            description="Get model suggestions for a given task type.",
            parameters={
                "type": "object",
                "properties": {
                    "task_type": {"type": "string", "description": "classification/regression/timeseries"},
                },
                "required": ["task_type"],
            },
            func=self._tool_suggest_models,
        )
        self.tools.register(
            name="generate_report",
            description="Generate an HTML report for an experiment.",
            parameters={
                "type": "object",
                "properties": {
                    "experiment_id": {"type": "string", "description": "Experiment ID"},
                },
                "required": ["experiment_id"],
            },
            func=self._tool_generate_report,
        )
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
        self.tools.register(
            name="optuna_refine",
            description="Refine hyperparameters around a baseline using Optuna with narrower search ranges.",
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {"type": "string", "description": "Path to CSV file"},
                    "target": {"type": "string", "description": "Target column"},
                    "task_type": {"type": "string", "description": "classification/regression"},
                    "n_trials": {"type": "integer", "description": "Number of refine trials", "default": 100},
                    "patience": {"type": "integer", "description": "Early stopping patience", "default": 20},
                },
                "required": ["data_path", "target", "task_type"],
            },
            func=self._tool_optuna_refine,
        )

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _tool_profile_data(self, data_path: str) -> Dict[str, Any]:
        result = profile_data(Path(data_path))
        self.memory.add(
            f"Profiled {data_path}: {result['n_rows']} rows, freq={result.get('frequency')}",
            agent_id="orchestrator",
        )
        return result

    def _tool_detect_problem(self, data_path: str, target: str) -> Dict[str, Any]:
        profile = profile_data(Path(data_path))
        result = self.problem_analyzer.analyze(profile, target, data_path=Path(data_path))
        self.memory.add(
            f"Detected problem type: {result['task_type']} for target={target}",
            agent_id="orchestrator",
        )
        return result

    def _tool_run_experiment(self, data_path: str, target: str, **kwargs) -> Dict[str, Any]:
        experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
        self.last_experiment_id = experiment_id

        task_type = kwargs.get("task_type", "auto")
        timestamp = kwargs.get("timestamp")
        time_limit = kwargs.get("time_limit", 300)
        preset = kwargs.get("preset", "medium_quality")
        id_column = kwargs.get("id_column", "id")

        self.memory.add(
            f"Starting experiment {experiment_id}: data={data_path}, target={target}, task_type={task_type}",
            agent_id="orchestrator",
        )

        # Auto-detect task type if needed
        if task_type == "auto":
            profile = profile_data(Path(data_path))
            analysis = self.problem_analyzer.analyze(profile, target, data_path=Path(data_path))
            task_type = analysis["task_type"]

        exp_dir = self.output_dir / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        if task_type == "timeseries" and timestamp:
            # Time series experiment
            model_dir = exp_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            search = TimeSeriesSearch(
                train_path=Path(data_path),
                target=target,
                timestamp=timestamp,
                id_column=id_column,
                output_dir=model_dir,
                preset=preset,
                time_limit=time_limit,
            )
            search_result = search.run()
        else:
            # Tabular experiment (classification or regression)
            model_dir = exp_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            search = TabularSearch(
                train_path=Path(data_path),
                target=target,
                output_dir=model_dir,
                preset=preset,
                time_limit=time_limit,
            )
            search_result = search.run()

        result = {
            "status": "success",
            "experiment_id": experiment_id,
            "task_type": task_type,
            "search_result": search_result,
            "output_dir": str(exp_dir),
        }

        # Save results
        (exp_dir / "results.json").write_text(
            json.dumps(result, default=str, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self.memory.add(
            f"Completed experiment {experiment_id}. Best model: {search_result.get('best_model')}, task_type={task_type}",
            agent_id="orchestrator",
        )
        return result

    def _tool_search_papers(self, query: str, max_results: int = 5) -> List[Dict]:
        return self.researcher.search_papers(query, max_results=max_results)

    def _tool_suggest_models(self, task_type: str) -> List[Dict]:
        return self.researcher.suggest_models(task_type)

    def _tool_generate_report(self, experiment_id: str) -> Dict:
        exp_dir = self.output_dir / experiment_id
        results_path = exp_dir / "results.json"
        if not results_path.exists():
            return {"error": f"No results found for experiment {experiment_id}"}

        results = json.loads(results_path.read_text(encoding="utf-8"))

        profile = results.get("profile", {})
        if not profile:
            profile = {"n_rows": "N/A", "n_columns": "N/A", "time_column_candidates": [], "frequency": None}

        report_data = {
            "profile": profile,
            "search_result": results.get("search_result", {}),
            "task_type": results.get("task_type", "unknown"),
        }

        report_path = self.analyst.generate_report(experiment_id, report_data, exp_dir / "reports")
        return {"report_path": str(report_path), "experiment_id": experiment_id}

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

    def _tool_optuna_refine(self, data_path: str, target: str, task_type: str, n_trials: int = 100, patience: int = 20) -> Dict:
        import importlib.util
        if not importlib.util.find_spec("optuna") or not importlib.util.find_spec("lightgbm"):
            return {"error": "optuna/lightgbm not installed. Install with: pip install optuna lightgbm"}
        from auton.tools.search.optuna_search import OptunaSearch
        search = OptunaSearch(mode="refine")
        return search.run(
            data_path=Path(data_path), target=target, task_type=task_type,
            n_trials=n_trials, patience=patience,
        )

    # ------------------------------------------------------------------
    # Auto-research loop
    # ------------------------------------------------------------------

    def auto_research(
        self,
        data_path: str,
        target: str,
        timestamp: Optional[str] = None,
        id_column: str = "id",
        max_iterations: int = 3,
        preset: str = "medium_quality",
        time_limit: int = 300,
    ) -> Dict:
        """
        Full automated research loop (7 steps):
        1. Profile data + detect problem type
        2. Analyze problem
        3. Feature engineering
        4. Run experiment on processed data
        5. Optuna trigger check (top-2 gap)
        6. Optuna refine (conditional)
        7. Generate report
        """
        # Step 1: Profile
        profile = profile_data(Path(data_path))
        analysis = self.problem_analyzer.analyze(profile, target, data_path=Path(data_path))
        task_type = analysis["task_type"]

        self.memory.add(
            f"Auto-research started: data={data_path}, target={target}, detected={task_type}",
            agent_id="orchestrator",
        )

        experiments = []
        optuna_result = None
        fe_result = None
        processed_path = data_path

        # Step 2: Problem analysis (already done above)
        # Step 3: Feature engineering (skip for timeseries)
        if task_type in ("classification", "regression"):
            try:
                fe_result = self._tool_engineer_features(
                    data_path=data_path, target=target, task_type=task_type,
                )
                processed_path = fe_result.get("processed_path", data_path)
                self.memory.add(
                    f"Feature engineering: {fe_result.get('shape_before')} -> {fe_result.get('shape_after')}",
                    agent_id="orchestrator",
                )
            except Exception as e:
                self.memory.add(f"Feature engineering skipped: {e}", agent_id="orchestrator")

        # Step 4: Run experiment on processed data
        baseline_result = self._tool_run_experiment(
            data_path=processed_path,
            target=target,
            timestamp=timestamp,
            id_column=id_column,
            task_type=task_type,
            preset=preset,
            time_limit=time_limit,
        )
        experiments.append(baseline_result)

        # Step 5-6: Optuna trigger check + conditional refine
        leaderboard = baseline_result.get("search_result", {}).get("leaderboard", [])
        if len(leaderboard) >= 2 and task_type in ("classification", "regression"):
            top1_score = leaderboard[0].get("score_test", 0)
            top2_score = leaderboard[1].get("score_test", 0)
            gap = abs(top1_score - top2_score)

            if gap < 0.005:
                try:
                    optuna_result = self._tool_optuna_refine(
                        data_path=processed_path,
                        target=target,
                        task_type=task_type,
                    )
                    self.memory.add(
                        f"Optuna refine: improvement={optuna_result.get('improvement', 'N/A')}",
                        agent_id="orchestrator",
                    )
                except Exception as e:
                    self.memory.add(f"Optuna refine skipped: {e}", agent_id="orchestrator")

        results_summary = {
            "status": "completed",
            "task_type": task_type,
            "analysis": analysis,
            "experiments": experiments,
            "total_iterations": 1,
            "feature_engineering": fe_result,
            "optuna_refine": optuna_result,
        }

        # Step 7: Generate report (enhanced)
        if experiments:
            best_exp = experiments[-1]
            report_data = {
                "profile": profile,
                "search_result": best_exp.get("search_result", {}),
                "task_type": task_type,
            }
            if fe_result:
                report_data["feature_engineering"] = fe_result
            if optuna_result:
                report_data["optuna_refine"] = optuna_result

            report = self.analyst.generate_report(
                best_exp["experiment_id"],
                report_data,
                Path(best_exp["output_dir"]) / "reports",
            )
            results_summary["report_path"] = str(report)

        self.memory.add(
            f"Auto-research completed: task_type={task_type}, "
            f"fe={'yes' if fe_result else 'no'}, optuna={'yes' if optuna_result else 'no'}",
            agent_id="orchestrator",
        )

        # Save overall results
        overall_path = self.output_dir / "auto_research_results.json"
        overall_path.write_text(
            json.dumps(results_summary, default=str, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return results_summary

    # ------------------------------------------------------------------
    # Chat interface (preserved)
    # ------------------------------------------------------------------

    async def chat(self, messages: List[Dict[str, str]]) -> str:
        if self.llm is None:
            raise RuntimeError("LLM client is not configured")

        full_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + messages

        response = self.llm.chat(
            messages=full_messages,
            tools=self.tools.list_schemas(),
            temperature=0.7,
        )

        if response.get("tool_calls"):
            tool_results = []
            for tc in response["tool_calls"]:
                name = tc["function"]["name"]
                args = tc["function"]["arguments"]
                try:
                    result = await self.tools.call_async(name, args)
                    result_text = json.dumps(result, ensure_ascii=False, default=str)
                except Exception as e:
                    result_text = f"Error: {e}"
                tool_results.append({
                    "tool_call_id": tc["id"],
                    "role": "tool",
                    "name": name,
                    "content": result_text,
                })

            assistant_msg = {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": tc["type"],
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        },
                    }
                    for tc in response["tool_calls"]
                ],
            }
            full_messages.append(assistant_msg)
            for tr in tool_results:
                full_messages.append({
                    "role": "tool",
                    "tool_call_id": tr["tool_call_id"],
                    "content": tr["content"],
                })

            final_response = self.llm.chat(
                messages=full_messages,
                tools=self.tools.list_schemas(),
                temperature=0.7,
            )
            return final_response.get("content") or ""

        return response.get("content") or ""

    # ------------------------------------------------------------------
    # Convenience wrapper (preserved)
    # ------------------------------------------------------------------

    def run_experiment(
        self,
        data_path: Path,
        target: str,
        timestamp: str,
        id_column: str = "id",
        preset: str = "medium_quality",
        time_limit: int = 300,
    ) -> Dict[str, Any]:
        return self._tool_run_experiment(
            data_path=str(data_path),
            target=target,
            timestamp=timestamp,
            id_column=id_column,
            preset=preset,
            time_limit=time_limit,
        )
