import os

from auton.config import Settings


def test_settings_loads_from_env():
    os.environ["ZHIPU_API_KEY"] = "test-key-123"
    os.environ["EXPERIMENT_DIR"] = "/tmp/auton_experiments"
    settings = Settings()
    assert settings.zhipu_api_key == "test-key-123"
    assert str(settings.experiment_dir) == "/tmp/auton_experiments"
