
"""Reproducible CPU execution utilities for deep learning."""

import random

import numpy as np
import torch

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_seed(seed: int) -> None:
    """Validate a seed shared by Python, NumPy and PyTorch."""

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError(
            "Seed must be an integer between 0 and 2**32 - 1"
        )


def set_random_seed(seed: int) -> None:
    """Initialize Python, NumPy and PyTorch random generators."""

    validate_seed(seed)

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    logger.info("Random seed initialized: %d", seed)


def create_generator(seed: int) -> torch.Generator:
    """Create an independent seeded CPU random generator."""

    validate_seed(seed)

    generator = torch.Generator(device="cpu")

    generator.manual_seed(seed)

    return generator


def configure_cpu_threads(num_threads: int) -> None:
    """Configure the number of PyTorch CPU computation threads."""

    if (
        isinstance(num_threads, bool)
        or not isinstance(num_threads, int)
        or num_threads <= 0
    ):
        raise ValueError(
            "CPU thread count must be a positive integer"
        )

    torch.set_num_threads(num_threads)

    logger.info(
        "PyTorch CPU threads: %d",
        torch.get_num_threads(),
    )


def configure_deterministic_execution(
    enabled: bool,
) -> None:
    """Enable or disable deterministic PyTorch algorithms."""

    if not isinstance(enabled, bool):
        raise ValueError(
            "Deterministic setting must be boolean"
        )

    torch.use_deterministic_algorithms(enabled)

    logger.info(
        "Deterministic execution: %s",
        enabled,
    )


def resolve_device(device_name: str) -> torch.device:
    """Resolve the configured CPU execution device."""

    if device_name != "cpu":
        raise ValueError(
            "Only CPU execution is supported "
            "by the current configuration"
        )

    return torch.device("cpu")


def configure_ann_runtime(
    seed: int | None = None,
) -> torch.device:
    """Initialize the configured ANN execution environment."""

    config = load_config()

    settings = config["modeling"]["ann"]

    selected_seed = (
        config["project"]["random_seed"]
        if seed is None
        else seed
    )

    validate_seed(selected_seed)

    device = resolve_device(
        settings["device"]
    )

    configure_cpu_threads(
        settings["num_threads"]
    )

    configure_deterministic_execution(
        settings["deterministic"]
    )

    set_random_seed(selected_seed)

    logger.info(
        "ANN runtime configured: device=%s, seed=%d",
        device,
        selected_seed,
    )

    return device
