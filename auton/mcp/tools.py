import json
from typing import Any, Callable, Dict

from auton.llm.tool_registry import ToolRegistry
from auton.mcp.manager import MCPManager


def build_mcp_tools(
    mcp_manager: MCPManager, registry: ToolRegistry
) -> Dict[str, Callable]:
    """Register all MCP tools into the given ToolRegistry.

    Returns a dict of wrapper functions keyed by registry tool name.
    """
    wrappers: Dict[str, Callable] = {}
    for server_name, tools in mcp_manager.tools.items():
        for tool in tools:
            registry_name = f"{server_name}_{tool.name}"

            async def _wrapper(
                _server=server_name,
                _tool=tool.name,
                **kwargs: Any,
            ) -> Any:
                result = await mcp_manager.call_tool(_server, _tool, kwargs)
                # Serialize result content for LLM consumption
                content_parts = []
                for item in result.content:
                    if getattr(item, "type", None) == "text":
                        content_parts.append(getattr(item, "text", ""))
                    else:
                        content_parts.append(str(item))
                return {
                    "server": _server,
                    "tool": _tool,
                    "content": "\n".join(content_parts),
                    "isError": result.isError,
                }

            # Build OpenAI-style schema from MCP inputSchema
            parameters = getattr(
                tool, "inputSchema", {"type": "object", "properties": {}}
            )
            registry.register(
                name=registry_name,
                description=f"[{server_name}] {tool.description}",
                parameters=parameters,
                func=_wrapper,
            )
            wrappers[registry_name] = _wrapper
    return wrappers
