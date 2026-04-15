import json
import os
from pathlib import Path

from auton.mcp.config import load_mcp_config


def test_load_mcp_config_replaces_env_vars(tmp_path):
    os.environ["TEST_MCP_KEY"] = "secret123"
    config = {
        "mcpServers": {
            "test-server": {
                "type": "http",
                "url": "https://example.com/mcp",
                "headers": {"Authorization": "Bearer {{TEST_MCP_KEY}}"},
            }
        }
    }
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(config))

    loaded = load_mcp_config(path)
    assert (
        loaded["mcpServers"]["test-server"]["headers"]["Authorization"]
        == "Bearer secret123"
    )
