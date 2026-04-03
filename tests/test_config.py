from pathlib import Path

from anima_vis_occany.config import DEFAULT_CONFIG_PATH, VisOccAnySettings, load_settings


def test_default_sequence_window() -> None:
    settings = VisOccAnySettings()
    assert settings.data.sequence_length_min == 6
    assert settings.data.sequence_length_max == 10
    assert settings.project.package_name == "anima_vis_occany"


def test_load_settings_from_default_toml() -> None:
    settings = load_settings(DEFAULT_CONFIG_PATH)
    assert settings.project.codename == "VIS-OCCANY"
    assert settings.compute.supports_cuda is True
    assert Path(DEFAULT_CONFIG_PATH).exists()
