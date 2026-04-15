import asyncio
import inspect
import json
from typing import Any, Callable, Dict, List


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Callable] = {}
        self._schemas: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        func: Callable,
    ):
        self._tools[name] = func
        self._schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }

    def get_schema(self, name: str) -> Dict[str, Any]:
        return self._schemas[name]

    def list_schemas(self) -> List[Dict[str, Any]]:
        return list(self._schemas.values())

    def call(self, name: str, arguments_json: str) -> Any:
        if name not in self._tools:
            raise ValueError(f"Tool {name} not found")
        arguments = json.loads(arguments_json)
        return self._tools[name](**arguments)

    async def call_async(self, name: str, arguments_json: str) -> Any:
        if name not in self._tools:
            raise ValueError(f"Tool {name} not found")
        arguments = json.loads(arguments_json)
        func = self._tools[name]
        result = func(**arguments)
        if inspect.iscoroutine(result):
            return await result
        if inspect.isawaitable(result):
            return await result
        # Sync function — run in thread to avoid blocking the event loop
        return await asyncio.to_thread(func, **arguments)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
