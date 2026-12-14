"""Unit tests for backend configuration and credential validation."""

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from api.settings import (
    build_backend_settings,
    build_database_credentials,
    load_backend_settings,
    read_environment,
    require_environment_value,
)


@pytest.fixture
def config() -> dict[str, Any]:
    """Return valid backend configuration."""

    return {
        "api": {
            "host": "127.0.0.1",
            "port": 8000,
            "performance_targets": {
                "p95_latency_ms": 400,
            },
            "batch": {
                "max_rows": 10000,
                "max_upload_bytes": 10485760,
            },
        },
        "database": {
            "pool_size": 5,
            "max_overflow": 5,
            "pool_timeout_seconds": 10,
            "connect_timeout_seconds": 5,
        },
    }


@pytest.fixture
def environment() -> dict[str, str]:
    """Return synthetic database credentials for testing."""

    return {
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "5432",
        "POSTGRES_DB": "test_database",
        "POSTGRES_USER": "test_user",
        "POSTGRES_PASSWORD": "synthetic_test_password",
    }


def test_valid_backend_settings(config, environment):
    settings = build_backend_settings(config, environment)

    assert settings.api.host == "127.0.0.1"
    assert settings.api.port == 8000
    assert settings.database.pool_size == 5
    assert settings.credentials.port == 5432


def test_performance_target(config, environment):
    settings = build_backend_settings(config, environment)

    assert settings.api.performance_targets.p95_latency_ms == 400


def test_batch_limits(config, environment):
    settings = build_backend_settings(config, environment)

    assert settings.api.batch.max_rows == 10000
    assert settings.api.batch.max_upload_bytes == 10485760


@pytest.mark.parametrize("section", ["api", "database"])
def test_missing_config_section(config, environment, section):
    del config[section]

    with pytest.raises(ValueError, match=section):
        build_backend_settings(config, environment)


@pytest.mark.parametrize(
    "port",
    [0, -1, 65536, "8000", True],
)
def test_invalid_api_port(config, environment, port):
    config["api"]["port"] = port

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


@pytest.mark.parametrize("host", ["", 123, None])
def test_invalid_api_host(config, environment, host):
    config["api"]["host"] = host

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


@pytest.mark.parametrize(
    "field",
    ["max_rows", "max_upload_bytes"],
)
@pytest.mark.parametrize("value", [0, -1, True, "100"])
def test_invalid_batch_limits(config, environment, field, value):
    config["api"]["batch"][field] = value

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


@pytest.mark.parametrize("value", [0, -1, True, "400"])
def test_invalid_performance_target(config, environment, value):
    config["api"]["performance_targets"]["p95_latency_ms"] = value

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


@pytest.mark.parametrize(
    "field",
    [
        "pool_size",
        "pool_timeout_seconds",
        "connect_timeout_seconds",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, "5"])
def test_invalid_pool_settings(config, environment, field, value):
    config["database"][field] = value

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


@pytest.mark.parametrize("value", [-1, True, "5"])
def test_invalid_max_overflow(config, environment, value):
    config["database"]["max_overflow"] = value

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


def test_zero_max_overflow(config, environment):
    config["database"]["max_overflow"] = 0

    settings = build_backend_settings(config, environment)

    assert settings.database.max_overflow == 0


@pytest.mark.parametrize("section", ["api", "database"])
def test_unknown_config_field(config, environment, section):
    config[section]["unexpected"] = True

    with pytest.raises(ValidationError):
        build_backend_settings(config, environment)


@pytest.mark.parametrize(
    "key",
    [
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    ],
)
def test_missing_environment_variable(environment, key):
    del environment[key]

    with pytest.raises(ValueError, match=key):
        build_database_credentials(environment)


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_blank_environment_variable(value):
    with pytest.raises(ValueError, match="POSTGRES_HOST"):
        require_environment_value(
            {"POSTGRES_HOST": value},
            "POSTGRES_HOST",
        )


@pytest.mark.parametrize("port", ["abc", "5432.5"])
def test_nonnumeric_database_port(environment, port):
    environment["POSTGRES_PORT"] = port

    with pytest.raises(ValueError, match="must be an integer"):
        build_database_credentials(environment)


@pytest.mark.parametrize("port", ["0", "-1", "65536"])
def test_out_of_range_database_port(environment, port):
    environment["POSTGRES_PORT"] = port

    with pytest.raises(ValidationError):
        build_database_credentials(environment)


def test_database_url(environment):
    credentials = build_database_credentials(environment)
    url = credentials.build_url()

    assert url.drivername == "postgresql+psycopg"
    assert url.host == "127.0.0.1"
    assert url.port == 5432
    assert url.database == "test_database"
    assert url.username == "test_user"


def test_password_hidden(environment):
    credentials = build_database_credentials(environment)
    password = environment["POSTGRES_PASSWORD"]

    assert password not in repr(credentials)
    assert password not in str(credentials.build_url())
    assert password not in credentials.model_dump_json()


def test_special_character_password(environment):
    password = "test@password:/?#%!"
    environment["POSTGRES_PASSWORD"] = password

    credentials = build_database_credentials(environment)

    assert credentials.build_url().password == password


def test_password_whitespace_preserved(environment):
    environment["POSTGRES_PASSWORD"] = " test password "

    credentials = build_database_credentials(environment)

    assert (
        credentials.password.get_secret_value()
        == " test password "
    )


def test_environment_file(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_HOST=localhost\nPOSTGRES_PORT=5432\n",
        encoding="utf-8",
    )

    values = read_environment(env_file, environ={})

    assert values["POSTGRES_HOST"] == "localhost"
    assert values["POSTGRES_PORT"] == "5432"


def test_environment_precedence(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_HOST=localhost\n",
        encoding="utf-8",
    )

    values = read_environment(
        env_file,
        environ={"POSTGRES_HOST": "postgres"},
    )

    assert values["POSTGRES_HOST"] == "postgres"


def test_missing_env_file(tmp_path: Path):
    values = read_environment(
        tmp_path / "missing.env",
        environ={"POSTGRES_HOST": "localhost"},
    )

    assert values["POSTGRES_HOST"] == "localhost"


def test_environment_without_value(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_HOST\n",
        encoding="utf-8",
    )

    values = read_environment(env_file, environ={})

    assert "POSTGRES_HOST" not in values


def test_environment_not_mutated(tmp_path: Path, monkeypatch):
    key = "CUSTOMER_BEHAVIOR_TEST_VARIABLE"
    monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        f"{key}=test_value\n",
        encoding="utf-8",
    )

    values = read_environment(env_file)

    assert values[key] == "test_value"
    assert key not in os.environ


def test_settings_immutable(config, environment):
    settings = build_backend_settings(config, environment)

    with pytest.raises(ValidationError):
        settings.api.port = 9000


def test_load_backend_settings(
    config,
    environment,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "api.settings.load_config",
        lambda: config,
    )

    settings = load_backend_settings(
        env_file=tmp_path / "missing.env",
        environ=environment,
    )

    assert settings.api.port == 8000
    assert settings.credentials.database == "test_database"