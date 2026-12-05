"""Centralized configuration loading and project path resolution."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Load and validate the project's YAML configuration."""

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must contain a YAML mapping."
        )

    required_sections = (
        "project",
        "paths",
        "dataset",
        "logging",
    )

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

        if not isinstance(config[section], dict):
            raise ValueError(
                f"Invalid configuration section: {section}"
            )

    return config


def get_project_path(relative_path: str) -> Path:
    """Resolve a configured path relative to the project root."""

    return PROJECT_ROOT / relative_path