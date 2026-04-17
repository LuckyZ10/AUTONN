import os
from pathlib import Path

from auton.config import Settings


def test_settings_loads_from_env():
    os.environ["ZHIPU_API_KEY"] = "zhipu-test-key-123"
    os.environ["EXPERIMENT_DIR"] = "/tmp/auton_experiments"
    settings = Settings()
    assert settings.zhipu_api_key == "zhipu-test-key-123"
    assert settings.zhipu_model == "glm-4-alltools"
    assert str(settings.experiment_dir) == str(Path("/tmp/auton_experiments"))
