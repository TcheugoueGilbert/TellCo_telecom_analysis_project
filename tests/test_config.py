from src.utils.config import AppConfig


def test_app_config_creates_independent_nested_defaults():
    first = AppConfig()
    second = AppConfig()

    assert first.database is not second.database
    assert first.model is not second.model
