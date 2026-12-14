"""Verify application lifecycle and dependency management."""

from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from api import lifecycle
from api.dependencies import (
    get_database,
    get_model_registry,
    get_persistence_service,
    get_prediction_service,
    get_resources,
    get_settings,
)
from api.lifecycle import (
    ApplicationResources,
    lifespan,
)


@pytest.fixture
def components(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Mock]:
    """Provide controlled application startup components."""

    settings = Mock()
    database = Mock()
    registry = Mock()

    prediction_service = Mock()
    persistence_service = Mock()

    database.check_health.return_value = True

    configure_logging = Mock()

    load_settings = Mock(
        return_value=settings
    )

    create_database = Mock(
        return_value=database
    )

    verify_schema = Mock()

    load_registry = Mock(
        return_value=registry
    )

    create_prediction_service = Mock(
        return_value=prediction_service
    )

    create_persistence_service = Mock(
        return_value=persistence_service
    )

    monkeypatch.setattr(
        lifecycle,
        "configure_logging",
        configure_logging,
    )

    monkeypatch.setattr(
        lifecycle,
        "load_backend_settings",
        load_settings,
    )

    monkeypatch.setattr(
        lifecycle,
        "create_database_manager",
        create_database,
    )

    monkeypatch.setattr(
        lifecycle,
        "verify_schema",
        verify_schema,
    )

    monkeypatch.setattr(
        lifecycle,
        "load_model_registry",
        load_registry,
    )

    monkeypatch.setattr(
        lifecycle,
        "PredictionService",
        create_prediction_service,
    )

    monkeypatch.setattr(
        lifecycle,
        "PredictionPersistenceService",
        create_persistence_service,
    )

    return {
        "settings": settings,
        "database": database,
        "registry": registry,
        "prediction_service": prediction_service,
        "persistence_service": persistence_service,
        "configure_logging": configure_logging,
        "load_settings": load_settings,
        "create_database": create_database,
        "verify_schema": verify_schema,
        "load_registry": load_registry,
        "create_prediction_service": (
            create_prediction_service
        ),
        "create_persistence_service": (
            create_persistence_service
        ),
    }


def test_successful_startup(
    components: dict[str, Mock],
) -> None:
    """Initialize all required application resources."""

    app = FastAPI(lifespan=lifespan)

    with TestClient(app):
        resources = app.state.resources

        assert isinstance(
            resources,
            ApplicationResources,
        )

        assert resources.settings is components["settings"]
        assert resources.database is components["database"]
        assert resources.registry is components["registry"]

        assert (
            resources.prediction_service
            is components["prediction_service"]
        )

        assert (
            resources.persistence_service
            is components["persistence_service"]
        )

        components[
            "configure_logging"
        ].assert_called_once_with()

        components[
            "load_settings"
        ].assert_called_once_with()

        components[
            "create_database"
        ].assert_called_once_with(
            components["settings"]
        )

        components[
            "database"
        ].check_health.assert_called_once_with()

        components[
            "verify_schema"
        ].assert_called_once_with(
            components["database"].engine
        )

        components[
            "load_registry"
        ].assert_called_once_with()

        components[
            "create_prediction_service"
        ].assert_called_once_with(
            components["registry"]
        )

        components[
            "create_persistence_service"
        ].assert_called_once_with(
            components["database"]
        )


def test_successful_shutdown(
    components: dict[str, Mock],
) -> None:
    """Release database resources after application shutdown."""

    app = FastAPI(lifespan=lifespan)

    with TestClient(app):
        assert app.state.resources is not None

        components[
            "database"
        ].dispose.assert_not_called()

    assert app.state.resources is None

    components[
        "database"
    ].dispose.assert_called_once_with()


def test_database_unavailable(
    components: dict[str, Mock],
) -> None:
    """Prevent startup when PostgreSQL is unavailable."""

    components[
        "database"
    ].check_health.return_value = False

    app = FastAPI(lifespan=lifespan)

    with pytest.raises(
        RuntimeError,
        match="Database readiness verification failed",
    ):
        with TestClient(app):
            pytest.fail(
                "Application must not start"
            )

    assert app.state.resources is None

    components[
        "database"
    ].dispose.assert_called_once_with()

    components[
        "load_registry"
    ].assert_not_called()


@pytest.mark.parametrize(
    "component",
    [
        "load_settings",
        "create_database",
    ],
)
def test_failure_before_database_initialization(
    components: dict[str, Mock],
    component: str,
) -> None:
    """Handle failures before a database manager is available."""

    components[component].side_effect = RuntimeError(
        "Initialization failed"
    )

    app = FastAPI(lifespan=lifespan)

    with pytest.raises(
        RuntimeError,
        match="Initialization failed",
    ):
        with TestClient(app):
            pytest.fail(
                "Application must not start"
            )

    assert app.state.resources is None

    components[
        "database"
    ].dispose.assert_not_called()

    components[
        "load_registry"
    ].assert_not_called()


@pytest.mark.parametrize(
    "component",
    [
        "verify_schema",
        "load_registry",
        "create_prediction_service",
        "create_persistence_service",
    ],
)
def test_failure_after_database_initialization(
    components: dict[str, Mock],
    component: str,
) -> None:
    """Release database resources after partial startup failures."""

    components[component].side_effect = RuntimeError(
        "Initialization failed"
    )

    app = FastAPI(lifespan=lifespan)

    with pytest.raises(
        RuntimeError,
        match="Initialization failed",
    ):
        with TestClient(app):
            pytest.fail(
                "Application must not start"
            )

    assert app.state.resources is None

    components[
        "database"
    ].dispose.assert_called_once_with()


def test_database_health_exception(
    components: dict[str, Mock],
) -> None:
    """Release resources when database health checking raises."""

    components[
        "database"
    ].check_health.side_effect = RuntimeError(
        "Health check failed"
    )

    app = FastAPI(lifespan=lifespan)

    with pytest.raises(
        RuntimeError,
        match="Health check failed",
    ):
        with TestClient(app):
            pytest.fail(
                "Application must not start"
            )

    assert app.state.resources is None

    components[
        "database"
    ].dispose.assert_called_once_with()


def test_logging_configuration_failure(
    components: dict[str, Mock],
) -> None:
    """Prevent startup when logging configuration fails."""

    components[
        "configure_logging"
    ].side_effect = ValueError(
        "Invalid logging configuration"
    )

    app = FastAPI(lifespan=lifespan)

    with pytest.raises(
        ValueError,
        match="Invalid logging configuration",
    ):
        with TestClient(app):
            pytest.fail(
                "Application must not start"
            )

    components[
        "load_settings"
    ].assert_not_called()

    components[
        "create_database"
    ].assert_not_called()


def test_resources_reused_across_requests(
    components: dict[str, Mock],
) -> None:
    """Avoid repeated model and database initialization."""

    app = FastAPI(lifespan=lifespan)

    @app.get("/test")
    def test_route(
        request: Request,
    ) -> dict[str, bool]:
        """Verify resource identity across requests."""

        resources = get_resources(request)

        return {
            "same_registry": (
                resources.registry
                is components["registry"]
            )
        }

    with TestClient(app) as client:

        for _ in range(5):
            response = client.get("/test")

            assert response.status_code == 200

            assert response.json() == {
                "same_registry": True
            }

    components[
        "load_registry"
    ].assert_called_once_with()

    components[
        "create_database"
    ].assert_called_once()


def test_dependency_resources(
    components: dict[str, Mock],
) -> None:
    """Return the existing initialized resource container."""

    app = FastAPI(lifespan=lifespan)

    with TestClient(app):

        request = Mock(spec=Request)
        request.app = app

        resources = get_resources(request)

        assert resources is app.state.resources


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        "invalid",
        object(),
    ],
)
def test_invalid_resources(
    value: object,
) -> None:
    """Reject unavailable or invalid application resources."""

    app = FastAPI()

    app.state.resources = value

    request = Mock(spec=Request)
    request.app = app

    with pytest.raises(HTTPException) as error:
        get_resources(request)

    assert error.value.status_code == 503

    assert error.value.detail == (
        "Application resources unavailable"
    )


def test_missing_resources() -> None:
    """Reject requests before application initialization."""

    app = FastAPI()

    request = Mock(spec=Request)
    request.app = app

    with pytest.raises(HTTPException) as error:
        get_resources(request)

    assert error.value.status_code == 503


@pytest.mark.parametrize(
    "dependency,attribute",
    [
        (get_database, "database"),
        (get_model_registry, "registry"),
        (
            get_prediction_service,
            "prediction_service",
        ),
        (
            get_persistence_service,
            "persistence_service",
        ),
        (get_settings, "settings"),
    ],
)
def test_dependency_returns_existing_component(
    components: dict[str, Mock],
    dependency,
    attribute: str,
) -> None:
    """Return existing components without recreating them."""

    app = FastAPI(lifespan=lifespan)

    with TestClient(app):

        resources = app.state.resources

        result = dependency(resources)

        assert result is components[attribute]


def test_unavailable_resources_http_response() -> None:
    """Return HTTP 503 when resources are unavailable."""

    from api.dependencies import ResourcesDependency

    app = FastAPI()

    @app.get("/test")
    def test_route(
        resources: ResourcesDependency,
    ) -> dict[str, bool]:
        """Represent a route requiring initialized resources."""

        return {
            "ready": resources is not None
        }

    with TestClient(app) as client:

        response = client.get("/test")

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Application resources unavailable"
    }