import pytest

from auton.mcp.manager import MCPManager
from auton.llm.tool_registry import ToolRegistry
from auton.mcp.tools import build_mcp_tools


@pytest.mark.asyncio
async def test_mcp_manager_mocked_tools(mocker, tmp_path):
    config = {
        "mcpServers": {
            "fake-server": {
                "type": "stdio",
                "command": "echo",
                "args": ["hello"],
            }
        }
    }
    config_path = tmp_path / "mcp.json"
    config_path.write_text(
        '{"mcpServers": {"fake-server": {"type": "stdio", "command": "echo", "args": ["hello"]}}}'
    )

    manager = MCPManager(config_path)

    # Mock stdio_client context manager
    mock_read = mocker.AsyncMock()
    mock_write = mocker.AsyncMock()
    mock_cm = mocker.AsyncMock()
    mock_cm.__aenter__ = mocker.AsyncMock(return_value=(mock_read, mock_write))
    mock_cm.__aexit__ = mocker.AsyncMock(return_value=None)

    mocker.patch("auton.mcp.manager.stdio_client", return_value=mock_cm)

    # Mock ClientSession
    mock_session_cls = mocker.patch("auton.mcp.manager.ClientSession")
    mock_session = mocker.AsyncMock()
    mock_session.initialize = mocker.AsyncMock()
    mock_session.aclose = mocker.AsyncMock()

    class FakeTool:
        name = "read_image"
        description = "Read an image"
        inputSchema = {"type": "object", "properties": {"path": {"type": "string"}}}

    mock_tools_response = mocker.MagicMock()
    mock_tools_response.tools = [FakeTool()]
    mock_session.list_tools = mocker.AsyncMock(return_value=mock_tools_response)

    mock_call_result = mocker.MagicMock()
    mock_call_result.content = [mocker.MagicMock(type="text", text="image description")]
    mock_call_result.isError = False
    mock_session.call_tool = mocker.AsyncMock(return_value=mock_call_result)

    mock_session_cls.return_value = mock_session

    async with manager:
        tools = manager.list_all_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "read_image"

        registry = ToolRegistry()
        build_mcp_tools(manager, registry)
        assert "fake-server_read_image" in registry

        result = await registry.call("fake-server_read_image", '{"path": "test.png"}')
        assert result["content"] == "image description"
