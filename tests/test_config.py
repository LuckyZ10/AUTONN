import os
from pathlib import Path

from auton.config import Settings


def test_settings_loads_from_env():
    os.environ["LLM_API_KEY"] = "test-key-123"
    os.environ["EXPERIMENT_DIR"] = "/tmp/auton_experiments"
    settings = Settings()
    assert settings.llm_api_key == "test-key-123"
    assert settings.llm_model == "deepseek-chat"
    assert str(settings.experiment_dir) == str(Path("/tmp/auton_experiments"))
