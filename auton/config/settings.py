from pathlib import Path

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = ConfigDict(case_sensitive=False, env_file=".env", env_file_encoding="utf-8")

    # Zhipu / OpenAI-compatible API
    zhipu_api_key: str = ""
    zhipu_base_url: str = "https://open.bigmodel.cn/api/coding/paas/v4"
    zhipu_model: str = "glm-4-alltools"

    experiment_dir: Path = Path("./experiments")
    gpu_count: int = 1
