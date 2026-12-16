"""Automated tests for the individual customer workspace."""

from dataclasses import dataclass
from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend import customer_workspace
from frontend import customer_explanation_service
from frontend import customer_lime_service
from frontend.customer_service import CustomerSearchResult
from frontend.data_service import DashboardDataError


@dataclass
class FakeLimeResult:
    """Synthetic local explanation for UI testing."""

    local_prediction: float
    fidelity_r2: float
    approximation_error: float
    classification_agreement: bool
    contributions: tuple


@dataclass
class FakeComparison:
    """Synthetic comparison metrics for UI testing."""

    overlap_count: int
    top_k: int
    direction_agreement_percentage: float
    features: tuple


def make_profile(customer_id, probability, churn_class):
    """Create a synthetic historical prediction profile."""
    return {
        "customer_id": customer_id,
        "country": "United Kingdom",
        "segment_name": "Dormant Low-Value Customers",
        "value_tier": "High Value",
        "prediction_id": customer_id,
        "prediction_date": date(2011, 9, 1),
        "prediction_horizon_days": 90,
        "churn_probability": probability,
        "churn_threshold": 0.5,
        "churn_class": churn_class,
        "predicted_clv": 19232.26,
        "churn_model_name": "lightgbm",
        "clv_model_name": "clv_regression",
        "churn_experiment_id": "test-churn",
        "clv_experiment_id": "test-clv",
    }


@pytest.fixture
def workspace(monkeypatch):
    """Prepare an isolated customer workspace with mocked services."""

    profiles = {
        14096: make_profile(14096, 0.565241, 1),
        16305: make_profile(16305, 0.497566, 0),
        12346: make_profile(12346, 0.628004, 1),
    }

    def lookup(database, customers, customer_id):
        if customer_id == 12367:
            return CustomerSearchResult(
                customer_id, "unscored", "Denmark"
            )

        if customer_id not in profiles:
            return CustomerSearchResult(
                customer_id, "not_found"
            )

        return CustomerSearchResult(
            customer_id,
            "scored",
            "United Kingdom",
            profiles[customer_id].copy(),
        )

    search = Mock(side_effect=lookup)

    dataset = Mock(
        return_value=pd.DataFrame(
            {"customer_id": list(profiles)}
        )
    )

    shap_table = pd.DataFrame({
        "feature_name": [
            f"numeric__feature_{index}"
            for index in range(60)
        ],
        "shap_value": [
            (-1) ** index * (60 - index) / 100
            for index in range(60)
        ],
    })

    shap = Mock(
        return_value=(None, shap_table)
    )

    def generate_lime(customer, features):
        probability = customer.profile[
            "churn_probability"
        ]

        local = (
            0.557257
            if customer.customer_id == 16305
            else 0.556881
        )

        fidelity = (
            0.0346
            if customer.customer_id == 12346
            else 0.2547
        )

        contributions = tuple(
            {
                "feature_name": f"numeric__feature_{index}",
                "weight": (-1) ** index / (index + 1),
                "rank": index + 1,
            }
            for index in range(10)
        )

        result = FakeLimeResult(
            local_prediction=local,
            fidelity_r2=fidelity,
            approximation_error=abs(probability - local),
            classification_agreement=(
                int(probability >= 0.5)
                == int(local >= 0.5)
            ),
            contributions=contributions,
        )

        comparison = FakeComparison(
            overlap_count=7,
            top_k=10,
            direction_agreement_percentage=100.0,
            features=tuple(
                {
                    "feature_name": f"feature_{index}",
                    "membership": "shared",
                }
                for index in range(7)
            ),
        )

        return result, comparison

    lime = Mock(side_effect=generate_lime)

    monkeypatch.setattr(
        customer_workspace,
        "search_customer",
        search,
    )

    monkeypatch.setattr(
        customer_workspace,
        "get_explanation_dataset",
        dataset,
    )

    monkeypatch.setattr(
        customer_explanation_service,
        "explain_customer_shap",
        shap,
    )

    monkeypatch.setattr(
        customer_lime_service,
        "explain_customer_lime",
        lime,
    )

    app = AppTest.from_string(
        """
import pandas as pd
from frontend.customer_workspace import render_customer_workspace

settings = {
    "visualization": {
        "currency_symbol": "\\u00A3",
        "template": "plotly_white",
    }
}

render_customer_workspace(
    None,
    pd.DataFrame(),
    settings,
)
""",
        default_timeout=60,
    ).run()

    assert not app.exception

    return app, search, dataset, shap, lime, profiles


def submit_search(app, customer_id):
    """Submit an individual customer search."""
    app.text_input(
        key="individual_customer_id"
    ).set_value(str(customer_id))

    next(
        button
        for button in app.button
        if button.label == "Search customer"
    ).click()

    app.run()

    assert not app.exception


def generate_explanations(app):
    """Execute the explanation-generation button."""
    app.button(
        key="individual_generate"
    ).click().run()

    assert not app.exception


def get_metrics(app):
    """Return displayed metrics by label."""
    return {
        metric.label: metric.value
        for metric in app.metric
    }


def test_initial_workspace(workspace):
    """Do not load data or models before a search."""
    app, search, dataset, shap, lime, _ = workspace

    assert len(app.info) == 1

    search.assert_not_called()
    dataset.assert_not_called()
    shap.assert_not_called()
    lime.assert_not_called()


def test_scored_customer(workspace):
    """Display the stored customer prediction."""
    app, search, dataset, shap, lime, _ = workspace

    submit_search(app, 14096)

    metrics = get_metrics(app)

    assert metrics["Predicted churn probability"] == "56.52%"
    assert metrics["Predicted CLV"] == "\u00A319,232.26"
    assert metrics["Model classification"] == "Churn"

    search.assert_called()
    dataset.assert_not_called()
    shap.assert_not_called()
    lime.assert_not_called()


@pytest.mark.parametrize(
    "customer_id",
    ["", "abc", "-1", "123.5", "1 OR 1=1"],
)
def test_invalid_customer_id(workspace, customer_id):
    """Reject invalid identifiers before database access."""
    app, search, dataset, _, _, _ = workspace

    submit_search(app, customer_id)

    assert len(app.warning) >= 1

    search.assert_not_called()
    dataset.assert_not_called()


def test_unscored_customer(workspace):
    """Handle a customer without a stored prediction."""
    app, _, dataset, _, _, _ = workspace

    submit_search(app, 12367)

    assert any(
        "has no prediction" in item.value
        for item in app.info
    )

    assert len(app.metric) == 0

    dataset.assert_not_called()


def test_unknown_customer(workspace):
    """Handle an unknown customer identifier."""
    app, _, dataset, _, _, _ = workspace

    submit_search(app, 18288)

    assert any(
        "was not found" in item.value
        for item in app.warning
    )

    dataset.assert_not_called()


def test_generate_explanations(workspace):
    """Display both explanations and their comparison."""
    app, _, dataset, shap, lime, _ = workspace

    submit_search(app, 14096)
    generate_explanations(app)

    dataset.assert_called_once()
    shap.assert_called_once()
    lime.assert_called_once()

    metrics = get_metrics(app)

    assert metrics["LIME surrogate output"] == "55.69%"
    assert metrics["Local fidelity (R²)"] == "0.2547"
    assert metrics["Top feature overlap"] == "7/10"
    assert metrics["Direction agreement"] == "100.00%"

    assert len(app.get("plotly_chart")) == 2
    assert len(app.dataframe) == 3


def test_classification_disagreement(workspace):
    """Keep the original classifier decision authoritative."""
    app, _, _, _, _, _ = workspace

    submit_search(app, 16305)
    generate_explanations(app)

    metrics = get_metrics(app)

    assert metrics["Model classification"] == "Non-churn"
    assert metrics["LIME surrogate output"] == "55.73%"

    assert any(
        "LIME disagrees with the classifier" in item.value
        for item in app.warning
    )


def test_low_fidelity_display(workspace):
    """Expose low surrogate fidelity without hiding it."""
    app, _, _, _, _, _ = workspace

    submit_search(app, 12346)
    generate_explanations(app)

    assert get_metrics(app)["Local fidelity (R²)"] == "0.0346"


def test_rerun_preserves_explanations(workspace):
    """Avoid recomputing explanations on ordinary reruns."""
    app, _, dataset, shap, lime, _ = workspace

    submit_search(app, 14096)
    generate_explanations(app)

    app.run()

    assert not app.exception

    dataset.assert_called_once()
    shap.assert_called_once()
    lime.assert_called_once()

    assert len(app.get("plotly_chart")) == 2


def test_new_customer_clears_explanations(workspace):
    """Prevent explanations from appearing under another customer."""
    app, _, _, shap, lime, _ = workspace

    submit_search(app, 14096)
    generate_explanations(app)

    submit_search(app, 16305)

    assert len(app.get("plotly_chart")) == 0

    assert get_metrics(app)[
        "Model classification"
    ] == "Non-churn"

    shap.assert_called_once()
    lime.assert_called_once()


def test_profile_change_invalidates_explanation(workspace):
    """Invalidate explanations if a stored profile changes."""
    app, _, _, _, _, profiles = workspace

    submit_search(app, 14096)
    generate_explanations(app)

    profiles[14096]["churn_probability"] = 0.60

    app.run()

    assert not app.exception

    assert len(app.get("plotly_chart")) == 0

    assert get_metrics(app)[
        "Predicted churn probability"
    ] == "60.00%"


def test_invalid_search_clears_explanations(workspace):
    """Clear previous results after an invalid search."""
    app, _, _, _, _, _ = workspace

    submit_search(app, 14096)
    generate_explanations(app)

    submit_search(app, "invalid")

    assert len(app.warning) >= 1
    assert len(app.get("plotly_chart")) == 0


def test_database_failure(workspace):
    """Show a controlled database error."""
    app, search, dataset, _, _, _ = workspace

    search.side_effect = DashboardDataError(
        "Synthetic database failure"
    )

    submit_search(app, 14096)

    assert any(
        "Unable to retrieve the customer profile" in item.value
        for item in app.error
    )

    dataset.assert_not_called()


def test_explanation_failure(workspace):
    """Handle explanation failure without stale results."""
    app, _, _, shap, _, _ = workspace

    submit_search(app, 14096)
    generate_explanations(app)

    shap.side_effect = ValueError(
        "Synthetic explanation failure"
    )

    generate_explanations(app)

    assert any(
        "Unable to generate verified explanations" in item.value
        for item in app.error
    )

    assert len(app.get("plotly_chart")) == 0
