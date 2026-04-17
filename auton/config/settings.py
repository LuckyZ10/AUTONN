from pathlib import Path

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = ConfigDict(case_sensitive=False, env_file=".env", env_file_encoding="utf-8")

    # OpenAI-compatible LLM API (DeepSeek, Zhipu, etc.)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    experiment_dir: Path = Path("./experiments")
    gpu_count: int = 1
