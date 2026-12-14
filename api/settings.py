"""Validated configuration for the customer behavior prediction API."""

import os
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy.engine import URL

from src.utils.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class SettingsModel(BaseModel):
    """Base model for immutable, strictly validated settings."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class PerformanceSettings(SettingsModel):
    """API performance acceptance targets."""

    p95_latency_ms: int = Field(gt=0)


class BatchSettings(SettingsModel):
    """Limits for batch prediction requests."""

    max_rows: int = Field(gt=0)
    max_upload_bytes: int = Field(gt=0)


class APISettings(SettingsModel):
    """Application server and request settings."""

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    performance_targets: PerformanceSettings
    batch: BatchSettings


class DatabasePoolSettings(SettingsModel):
    """SQLAlchemy connection pool configuration."""

    pool_size: int = Field(gt=0)
    max_overflow: int = Field(ge=0)
    pool_timeout_seconds: int = Field(gt=0)
    connect_timeout_seconds: int = Field(gt=0)


class DatabaseCredentials(SettingsModel):
    """PostgreSQL connection credentials."""

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    database: str = Field(min_length=1)
    username: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1, repr=False)

    def build_url(self) -> URL:
        """Construct a PostgreSQL URL without manual escaping."""

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.username,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.database,
        )


class BackendSettings(SettingsModel):
    """Complete validated backend configuration."""

    api: APISettings
    database: DatabasePoolSettings
    credentials: DatabaseCredentials


def read_environment(
    env_file: Path = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Read dotenv settings with environment variable precedence."""

    values: dict[str, str] = {}

    if env_file.is_file():
        values.update(
            {
                key: value
                for key, value in dotenv_values(
                    env_file,
                    interpolate=False,
                ).items()
                if value is not None
            }
        )

    source = os.environ if environ is None else environ
    values.update(source)

    return values


def require_environment_value(
    environment: Mapping[str, str],
    key: str,
) -> str:
    """Return a required nonempty environment variable."""

    value = environment.get(key)

    if value is None or not value.strip():
        raise ValueError(
            f"Missing required environment variable: {key}"
        )

    return value


def build_database_credentials(
    environment: Mapping[str, str],
) -> DatabaseCredentials:
    """Validate PostgreSQL credentials from environment values."""

    host = require_environment_value(
        environment,
        "POSTGRES_HOST",
    )
    port_value = require_environment_value(
        environment,
        "POSTGRES_PORT",
    )
    database = require_environment_value(
        environment,
        "POSTGRES_DB",
    )
    username = require_environment_value(
        environment,
        "POSTGRES_USER",
    )
    password = require_environment_value(
        environment,
        "POSTGRES_PASSWORD",
    )

    try:
        port = int(port_value)
    except ValueError:
        raise ValueError(
            "POSTGRES_PORT must be an integer"
        ) from None

    return DatabaseCredentials(
        host=host.strip(),
        port=port,
        database=database.strip(),
        username=username.strip(),
        password=SecretStr(password),
    )


def build_backend_settings(
    config: Mapping[str, Any],
    environment: Mapping[str, str],
) -> BackendSettings:
    """Construct validated backend settings from explicit inputs."""

    for section in ("api", "database"):
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

    return BackendSettings(
        api=APISettings.model_validate(config["api"]),
        database=DatabasePoolSettings.model_validate(
            config["database"]
        ),
        credentials=build_database_credentials(environment),
    )


def load_backend_settings(
    env_file: Path = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> BackendSettings:
    """Load backend configuration from YAML and environment."""

    config = load_config()
    environment = read_environment(env_file, environ)

    return build_backend_settings(config, environment)