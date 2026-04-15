import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client

from auton.mcp.config import load_mcp_config


class MCPManager:
    """Manages multiple MCP servers (stdio and http/sse)."""

    def __init__(self, config_path: Path):
        self.config_path = config_path
        self._config = load_mcp_config(config_path)
        self._sessions: Dict[str, ClientSession] = {}
        self._tools: Dict[str, List[Dict[str, Any]]] = {}
        self._context_managers: Dict[str, Any] = {}

    @property
    def tools(self) -> Dict[str, List[Dict[str, Any]]]:
        return self._tools

    async def connect_all(self):
        servers = self._config.get("mcpServers", {})
        for name, cfg in servers.items():
            await self._connect_server(name, cfg)

    async def disconnect_all(self):
        for name in list(self._sessions.keys()):
            await self._disconnect_server(name)

    async def _connect_server(self, name: str, cfg: Dict[str, Any]):
        server_type = cfg.get("type", "stdio")
        if server_type == "stdio":
            await self._connect_stdio(name, cfg)
        elif server_type in ("http", "sse"):
            await self._connect_http(name, cfg)
        else:
            raise ValueError(f"Unsupported MCP server type: {server_type}")

    async def _connect_stdio(self, name: str, cfg: Dict[str, Any]):
        env = cfg.get("env", {})
        params = StdioServerParameters(
            command=cfg["command"],
            args=cfg.get("args", []),
            env=env if env else None,
        )
        cm = stdio_client(params)
        read, write = await cm.__aenter__()
        self._context_managers[name] = cm
        session = ClientSession(read, write)
        await session.initialize()
        self._sessions[name] = session
        tools_response = await session.list_tools()
        self._tools[name] = tools_response.tools

    async def _connect_http(self, name: str, cfg: Dict[str, Any]):
        url = cfg["url"]
        headers = cfg.get("headers", {})
        cm = sse_client(url, headers=headers)
        read, write = await cm.__aenter__()
        self._context_managers[name] = cm
        session = ClientSession(read, write)
        await session.initialize()
        self._sessions[name] = session
        tools_response = await session.list_tools()
        self._tools[name] = tools_response.tools

    async def _disconnect_server(self, name: str):
        session = self._sessions.pop(name, None)
        if session:
            await session.aclose()
        cm = self._context_managers.pop(name, None)
        if cm:
            await cm.__aexit__(None, None, None)

    async def call_tool(
        self, server_name: str, tool_name: str, arguments: Dict[str, Any]
    ) -> Any:
        session = self._sessions.get(server_name)
        if session is None:
            raise RuntimeError(f"MCP server {server_name} is not connected")
        result = await session.call_tool(tool_name, arguments=arguments)
        return result

    def list_all_tools(self) -> List[Dict[str, Any]]:
        """Return all tools from all servers, prefixed with server_name."""
        all_tools = []
        for server_name, tools in self._tools.items():
            for tool in tools:
                all_tools.append(
                    {
                        "server": server_name,
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": getattr(tool, "inputSchema", {}),
                    }
                )
        return all_tools

    async def __aenter__(self):
        await self.connect_all()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.disconnect_all()
