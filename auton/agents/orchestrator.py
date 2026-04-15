import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from auton.agents.experimenter import ExperimenterAgent
from auton.llm.anthropic_client import AnthropicCodingClient
from auton.llm.client import ZhipuCodingClient
from auton.llm.tool_registry import ToolRegistry
from auton.memory.store import MemoryStore
from auton.mcp.manager import MCPManager
from auton.mcp.tools import build_mcp_tools
from auton.tools.data.profiler import profile_data


_SYSTEM_PROMPT = """You are an expert Machine Learning and Deep Learning research assistant. Your goal is to help users explore their data and find the best predictive models.

You have access to tools for data profiling and running automated machine learning experiments. Always think step by step:
1. If the user provides a dataset, first profile it to understand its structure.
2. Then run an experiment with appropriate parameters.
3. Summarize the results clearly for the user.

Be concise but thorough. When calling tools, make sure arguments are valid JSON."""


class OrchestratorAgent:
    def __init__(
        self,
        memory: MemoryStore,
        output_dir: Path,
        llm_client: Optional[Any] = None,
        mcp_config_path: Optional[Path] = None,
    ):
        self.memory = memory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm_client or AnthropicCodingClient()
        self.tools = ToolRegistry()
        self._register_tools()
        self.mcp_manager: Optional[MCPManager] = None
        self.mcp_config_path = mcp_config_path

    async def initialize(self):
        """Connect to MCP servers if configured."""
        if self.mcp_config_path and self.mcp_config_path.exists():
            self.mcp_manager = MCPManager(self.mcp_config_path)
            await self.mcp_manager.connect_all()
            build_mcp_tools(self.mcp_manager, self.tools)
            self.memory.add(
                f"MCP servers connected: {list(self.mcp_manager.tools.keys())}",
                agent_id="orchestrator",
            )

    async def close(self):
        if self.mcp_manager:
            await self.mcp_manager.disconnect_all()
            self.mcp_manager = None

    def _register_tools(self):
        self.tools.register(
            name="profile_data",
            description="Analyze a CSV file and return data statistics, types, missing values, and time-series frequency detection.",
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {
                        "type": "string",
                        "description": "Absolute or relative path to the CSV file",
                    },
                },
                "required": ["data_path"],
            },
            func=self._tool_profile_data,
        )
        self.tools.register(
            name="run_experiment",
            description="Run a full AutoGluon time-series experiment: data profiling, model training, and saving the best model.",
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {
                        "type": "string",
                        "description": "Path to the CSV file",
                    },
                    "target": {
                        "type": "string",
                        "description": "Name of the target column to predict",
                    },
                    "timestamp": {
                        "type": "string",
                        "description": "Name of the timestamp column",
                    },
                    "id_column": {
                        "type": "string",
                        "description": "Name of the series ID column",
                        "default": "id",
                    },
                    "preset": {
                        "type": "string",
                        "description": "AutoGluon quality preset: fast_training, medium_quality, high_quality, best_quality",
                        "default": "medium_quality",
                    },
                    "time_limit": {
                        "type": "integer",
                        "description": "Time limit in seconds for training",
                        "default": 300,
                    },
                },
                "required": ["data_path", "target", "timestamp"],
            },
            func=self._tool_run_experiment,
        )

    def _tool_profile_data(self, data_path: str) -> Dict[str, Any]:
        result = profile_data(Path(data_path))
        self.memory.add(
            f"Profiled {data_path}: {result['n_rows']} rows, freq={result.get('frequency')}",
            agent_id="orchestrator",
        )
        return result

    def _tool_run_experiment(
        self, data_path: str, target: str, timestamp: str, **kwargs
    ) -> Dict[str, Any]:
        experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
        preset = kwargs.get("preset", "medium_quality")
        time_limit = kwargs.get("time_limit", 300)
        id_column = kwargs.get("id_column", "id")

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
            data_path=Path(data_path),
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

    async def chat(self, messages: List[Dict[str, str]]) -> str:
        if self.llm is None:
            raise RuntimeError("LLM client is not configured")

        full_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + messages

        # First LLM call
        response = self.llm.chat(
            messages=full_messages,
            tools=self.tools.list_schemas(),
            temperature=0.7,
        )

        # Handle tool calls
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
                tool_results.append(
                    {
                        "tool_call_id": tc["id"],
                        "role": "tool",
                        "name": name,
                        "content": result_text,
                    }
                )

            # Append assistant message with tool_calls + tool results
            assistant_msg = {
                "role": "assistant",
                "content": response.get("content") or "",
            }
            # OpenAI format requires tool_calls in assistant message for context
            assistant_msg["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": tc["type"],
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                }
                for tc in response["tool_calls"]
            ]
            full_messages.append(assistant_msg)
            for tr in tool_results:
                full_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr["tool_call_id"],
                        "content": tr["content"],
                    }
                )

            # Second LLM call to get final answer
            final_response = self.llm.chat(
                messages=full_messages,
                tools=self.tools.list_schemas(),
                temperature=0.7,
            )
            return final_response.get("content") or ""

        return response.get("content") or ""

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
