import json
import os
import re
from pathlib import Path
from typing import Any, Dict


def load_mcp_config(config_path: Path) -> Dict[str, Any]:
    """Load MCP config from JSON, replacing {{ENV_VAR}} placeholders."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = f.read()

    def replacer(match: re.Match) -> str:
        env_var = match.group(1)
        value = os.environ.get(env_var, "")
        return value

    raw = re.sub(r"\{\{(\w+)\}\}", replacer, raw)
    return json.loads(raw)
