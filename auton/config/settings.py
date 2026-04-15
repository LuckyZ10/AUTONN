from pathlib import Path

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = ConfigDict(case_sensitive=False)

    zhipu_api_key: str
    experiment_dir: Path = Path("./experiments")
    gpu_count: int = 1
