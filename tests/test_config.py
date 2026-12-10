"""Tests for configuration caching and validation."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from src.utils import config as config_module


VALID_CONFIG = """
project:
  random_seed: 42
paths:
  processed_data: data/processed
dataset:
  name: online_retail_ii
logging:
  level: INFO
modeling:
  autoencoder:
    features:
      - monetary_total
      - frequency
"""


@pytest.fixture(autouse=True)
def reset_config_cache() -> Any:
    """Isolate the configuration cache between tests."""

    config_module._parse_config.cache_clear()

    yield

    config_module._parse_config.cache_clear()


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """Create a valid temporary YAML configuration."""

    path = tmp_path / "config.yaml"

    path.write_text(
        VALID_CONFIG,
        encoding="utf-8",
    )

    return path


def test_load_valid_configuration(
    config_file: Path,
) -> None:
    result = config_module.load_config(config_file)

    assert isinstance(result, dict)

    assert result["project"]["random_seed"] == 42

    assert result["logging"]["level"] == "INFO"


def test_default_project_configuration() -> None:
    result = config_module.load_config()

    assert isinstance(result, dict)

    assert {
        "project",
        "paths",
        "dataset",
        "logging",
    }.issubset(result)


def test_cache_reuses_parsed_content(
    config_file: Path,
) -> None:
    for _ in range(10):
        config_module.load_config(config_file)

    info = config_module._parse_config.cache_info()

    assert info.misses == 1
    assert info.hits == 9
    assert info.currsize == 1


def test_yaml_parsed_only_once(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = config_module.yaml.safe_load

    calls = 0

    def tracked_load(content: str) -> Any:
        nonlocal calls

        calls += 1

        return original(content)

    monkeypatch.setattr(
        config_module.yaml,
        "safe_load",
        tracked_load,
    )

    for _ in range(20):
        config_module.load_config(config_file)

    assert calls == 1


def test_independent_configuration_objects(
    config_file: Path,
) -> None:
    first = config_module.load_config(config_file)

    second = config_module.load_config(config_file)

    assert first == second
    assert first is not second

    assert first["project"] is not second["project"]


def test_nested_dictionary_mutation_isolated(
    config_file: Path,
) -> None:
    first = config_module.load_config(config_file)

    first["project"]["random_seed"] = 999

    second = config_module.load_config(config_file)

    assert second["project"]["random_seed"] == 42


def test_nested_list_mutation_isolated(
    config_file: Path,
) -> None:
    first = config_module.load_config(config_file)

    first["modeling"]["autoencoder"][
        "features"
    ].append("unexpected_feature")

    second = config_module.load_config(config_file)

    assert second["modeling"]["autoencoder"][
        "features"
    ] == [
        "monetary_total",
        "frequency",
    ]


def test_deleted_section_does_not_corrupt_cache(
    config_file: Path,
) -> None:
    first = config_module.load_config(config_file)

    first.pop("project")

    second = config_module.load_config(config_file)

    assert "project" in second


def test_configuration_changes_detected(
    config_file: Path,
) -> None:
    first = config_module.load_config(config_file)

    config_file.write_text(
        VALID_CONFIG.replace(
            "random_seed: 42",
            "random_seed: 99",
        ),
        encoding="utf-8",
    )

    second = config_module.load_config(config_file)

    assert first["project"]["random_seed"] == 42
    assert second["project"]["random_seed"] == 99

    info = config_module._parse_config.cache_info()

    assert info.misses == 2


def test_same_size_configuration_change(
    config_file: Path,
) -> None:
    original_size = config_file.stat().st_size

    config_module.load_config(config_file)

    config_file.write_text(
        VALID_CONFIG.replace(
            "random_seed: 42",
            "random_seed: 43",
        ),
        encoding="utf-8",
    )

    assert config_file.stat().st_size == original_size

    result = config_module.load_config(config_file)

    assert result["project"]["random_seed"] == 43


def test_different_configuration_files(
    config_file: Path,
    tmp_path: Path,
) -> None:
    other = tmp_path / "other.yaml"

    other.write_text(
        VALID_CONFIG.replace(
            "random_seed: 42",
            "random_seed: 17",
        ),
        encoding="utf-8",
    )

    first = config_module.load_config(config_file)

    second = config_module.load_config(other)

    assert first["project"]["random_seed"] == 42
    assert second["project"]["random_seed"] == 17


def test_identical_content_reuses_cache(
    config_file: Path,
    tmp_path: Path,
) -> None:
    other = tmp_path / "other.yaml"

    other.write_text(
        VALID_CONFIG,
        encoding="utf-8",
    )

    config_module.load_config(config_file)
    config_module.load_config(other)

    info = config_module._parse_config.cache_info()

    assert info.misses == 1
    assert info.hits == 1


def test_cache_size_is_bounded(
    config_file: Path,
) -> None:
    for seed in range(12):

        config_file.write_text(
            VALID_CONFIG.replace(
                "random_seed: 42",
                f"random_seed: {seed}",
            ),
            encoding="utf-8",
        )

        config_module.load_config(config_file)

    info = config_module._parse_config.cache_info()

    assert info.maxsize == 8
    assert info.currsize == 8
    assert info.misses == 12


def test_missing_configuration_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        FileNotFoundError,
        match="Configuration file not found",
    ):
        config_module.load_config(
            tmp_path / "missing.yaml"
        )


def test_deleted_configuration_not_cached(
    config_file: Path,
) -> None:
    config_module.load_config(config_file)

    config_file.unlink()

    with pytest.raises(FileNotFoundError):
        config_module.load_config(config_file)


def test_directory_is_not_configuration(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        config_module.load_config(tmp_path)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "null",
        "42",
        "hello",
        "- item1\n- item2",
    ],
)
def test_invalid_yaml_mapping(
    config_file: Path,
    content: str,
) -> None:
    config_file.write_text(
        content,
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="YAML mapping",
    ):
        config_module.load_config(config_file)


@pytest.mark.parametrize(
    "section",
    ["project", "paths", "dataset", "logging"],
)
def test_missing_required_section(
    config_file: Path,
    section: str,
) -> None:
    content = yaml.safe_load(VALID_CONFIG)

    content.pop(section)

    config_file.write_text(
        yaml.safe_dump(content),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=f"Missing configuration section: {section}",
    ):
        config_module.load_config(config_file)


@pytest.mark.parametrize(
    "section",
    ["project", "paths", "dataset", "logging"],
)
@pytest.mark.parametrize(
    "value",
    [None, 42, "invalid", []],
)
def test_invalid_required_section(
    config_file: Path,
    section: str,
    value: Any,
) -> None:
    content = yaml.safe_load(VALID_CONFIG)

    content[section] = value

    config_file.write_text(
        yaml.safe_dump(content),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=f"Invalid configuration section: {section}",
    ):
        config_module.load_config(config_file)


def test_invalid_yaml_syntax(
    config_file: Path,
) -> None:
    config_file.write_text(
        "project: [",
        encoding="utf-8",
    )

    with pytest.raises(yaml.YAMLError):
        config_module.load_config(config_file)


def test_invalid_content_does_not_return_stale_cache(
    config_file: Path,
) -> None:
    config_module.load_config(config_file)

    config_file.write_text(
        "invalid: true",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        config_module.load_config(config_file)


def test_recovery_after_invalid_configuration(
    config_file: Path,
) -> None:
    config_file.write_text(
        "invalid: true",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        config_module.load_config(config_file)

    config_file.write_text(
        VALID_CONFIG,
        encoding="utf-8",
    )

    result = config_module.load_config(config_file)

    assert result["project"]["random_seed"] == 42


def test_unsafe_yaml_tag_rejected(
    config_file: Path,
) -> None:
    config_file.write_text(
        "!!python/object:builtins.object {}",
        encoding="utf-8",
    )

    with pytest.raises(yaml.YAMLError):
        config_module.load_config(config_file)


def test_project_path_resolution() -> None:
    result = config_module.get_project_path(
        "data/processed"
    )

    assert result == (
        config_module.PROJECT_ROOT
        / "data"
        / "processed"
    )