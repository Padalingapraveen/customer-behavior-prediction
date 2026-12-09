
"""Tests for reproducible deep learning execution."""

import random

import numpy as np
import pytest
import torch

from src.models.ann_model import build_ann
from src.utils.reproducibility import (
    configure_ann_runtime,
    configure_cpu_threads,
    configure_deterministic_execution,
    create_generator,
    resolve_device,
    set_random_seed,
    validate_seed,
)


@pytest.fixture(autouse=True)
def restore_runtime():
    """Restore global runtime settings after each test."""

    python_state = random.getstate()

    numpy_state = np.random.get_state()

    torch_state = torch.random.get_rng_state()

    threads = torch.get_num_threads()

    deterministic = (
        torch.are_deterministic_algorithms_enabled()
    )

    warn_only = (
        torch.is_deterministic_algorithms_warn_only_enabled()
    )

    yield

    random.setstate(python_state)

    np.random.set_state(numpy_state)

    torch.random.set_rng_state(torch_state)

    torch.set_num_threads(threads)

    torch.use_deterministic_algorithms(
        deterministic,
        warn_only=warn_only,
    )


@pytest.mark.parametrize(
    "seed",
    [0, 42, 2**32 - 1],
)
def test_valid_seed(seed: int) -> None:
    validate_seed(seed)


@pytest.mark.parametrize(
    "seed",
    [-1, 2**32, True, 1.5, "42", None],
)
def test_invalid_seed(seed) -> None:
    with pytest.raises(ValueError):
        validate_seed(seed)


def test_python_reproducibility() -> None:
    set_random_seed(42)

    first = [random.random() for _ in range(10)]

    set_random_seed(42)

    second = [random.random() for _ in range(10)]

    assert first == second


def test_numpy_reproducibility() -> None:
    set_random_seed(42)

    first = np.random.rand(10)

    set_random_seed(42)

    second = np.random.rand(10)

    np.testing.assert_array_equal(
        first,
        second,
    )


def test_torch_reproducibility() -> None:
    set_random_seed(42)

    first = torch.rand(10)

    set_random_seed(42)

    second = torch.rand(10)

    assert torch.equal(first, second)


def test_different_seeds() -> None:
    set_random_seed(42)

    first = torch.rand(10)

    set_random_seed(43)

    second = torch.rand(10)

    assert not torch.equal(first, second)


def test_generator_reproducibility() -> None:
    first = torch.randperm(
        100,
        generator=create_generator(42),
    )

    second = torch.randperm(
        100,
        generator=create_generator(42),
    )

    assert torch.equal(first, second)


def test_generator_independence() -> None:
    set_random_seed(42)

    before = torch.random.get_rng_state().clone()

    generator = create_generator(100)

    torch.randperm(
        100,
        generator=generator,
    )

    after = torch.random.get_rng_state()

    assert torch.equal(before, after)


def test_configure_cpu_threads() -> None:
    configure_cpu_threads(2)

    assert torch.get_num_threads() == 2


@pytest.mark.parametrize(
    "threads",
    [0, -1, True, 2.5, "4"],
)
def test_invalid_cpu_threads(threads) -> None:
    with pytest.raises(ValueError):
        configure_cpu_threads(threads)


def test_enable_deterministic_execution() -> None:
    configure_deterministic_execution(True)

    assert (
        torch.are_deterministic_algorithms_enabled()
    )


def test_disable_deterministic_execution() -> None:
    configure_deterministic_execution(False)

    assert not (
        torch.are_deterministic_algorithms_enabled()
    )


@pytest.mark.parametrize(
    "enabled",
    [1, 0, "true", None],
)
def test_invalid_deterministic_setting(
    enabled,
) -> None:
    with pytest.raises(ValueError):
        configure_deterministic_execution(
            enabled
        )


def test_resolve_cpu_device() -> None:
    assert resolve_device("cpu") == (
        torch.device("cpu")
    )


@pytest.mark.parametrize(
    "device",
    ["cuda", "mps", "invalid", None],
)
def test_unsupported_device(device) -> None:
    with pytest.raises(ValueError):
        resolve_device(device)


def test_configured_runtime() -> None:
    device = configure_ann_runtime()

    assert device.type == "cpu"

    assert torch.get_num_threads() == 4

    assert (
        torch.are_deterministic_algorithms_enabled()
    )

    assert torch.initial_seed() == 42


def test_runtime_seed_override() -> None:
    configure_ann_runtime(seed=123)

    assert torch.initial_seed() == 123


def test_model_initialization_reproducibility() -> None:
    configure_ann_runtime(seed=42)

    first = build_ann(60)

    configure_ann_runtime(seed=42)

    second = build_ann(60)

    for first_parameter, second_parameter in zip(
        first.parameters(),
        second.parameters(),
    ):
        assert torch.equal(
            first_parameter,
            second_parameter,
        )


def test_training_output_reproducibility() -> None:
    features = torch.ones(16, 60)

    configure_ann_runtime(seed=42)

    first = build_ann(60)

    first.train()

    first_output = first(features)

    configure_ann_runtime(seed=42)

    second = build_ann(60)

    second.train()

    second_output = second(features)

    assert torch.equal(
        first_output,
        second_output,
    )
