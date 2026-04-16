import os
from pathlib import Path

from auton.config import Settings


def test_settings_loads_from_env():
    os.environ["ANTHROPIC_API_KEY"] = "ant-test-key-123"
    os.environ["ZHIPU_API_KEY"] = "zhipu-test-key-123"
    os.environ["EXPERIMENT_DIR"] = "/tmp/auton_experiments"
    settings = Settings()
    assert settings.anthropic_api_key == "ant-test-key-123"
    assert settings.anthropic_model == "glm-5.1"
    assert settings.zhipu_api_key == "zhipu-test-key-123"
    assert str(settings.experiment_dir) == str(Path("/tmp/auton_experiments"))
