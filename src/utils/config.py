"""Centralized configuration loading and project path resolution."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@lru_cache(maxsize=8)
def _parse_config(
    content: str,
) -> dict[str, Any]:
    """Parse and validate YAML content using a bounded cache."""

    config = yaml.safe_load(content)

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


def load_config(
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Load configuration with safe content-based caching.

    Configuration content is read on every call to detect
    modifications. Unchanged content reuses the cached
    parsed mapping.

    An independent deep copy is returned to prevent callers
    from modifying the cached configuration.
    """

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    content = config_path.read_text(
        encoding="utf-8",
    )

    return deepcopy(
        _parse_config(content)
    )


def get_project_path(relative_path: str) -> Path:
    """Resolve a configured path relative to the project root."""

    return PROJECT_ROOT / relative_path