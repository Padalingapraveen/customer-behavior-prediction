"""Centralized application logging configuration."""

import logging

from src.utils.config import load_config


def configure_logging() -> None:
    """Configure application logging using YAML settings."""

    config = load_config()
    settings = config["logging"]

    level_name = str(
        settings.get("level", "INFO")
    ).upper()

    level = getattr(logging, level_name, None)

    if not isinstance(level, int):
        raise ValueError(
            f"Invalid logging level: {level_name}"
        )

    logging.basicConfig(
        level=level,
        format=settings["format"],
        datefmt=settings["date_format"],
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named application logger."""

    return logging.getLogger(name)