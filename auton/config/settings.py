from pathlib import Path

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = ConfigDict(case_sensitive=False, env_file=".env", env_file_encoding="utf-8")

    # Anthropic-compatible (same as local Claude Code)
    anthropic_api_key: str
    anthropic_base_url: str = "https://open.bigmodel.cn/api/anthropic"
    anthropic_model: str = "glm-5.1"
    anthropic_max_tokens: int = 8192

    # Native Zhipu fallback
    zhipu_api_key: str = ""
    zhipu_base_url: str = "https://open.bigmodel.cn/api/coding/paas/v4"
    zhipu_model: str = "glm-4-alltools"

    experiment_dir: Path = Path("./experiments")
    gpu_count: int = 1
