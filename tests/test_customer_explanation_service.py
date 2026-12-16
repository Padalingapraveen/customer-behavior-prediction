"""Integration tests for individual customer SHAP explanations."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api.database import create_database_manager
from frontend.customer_explanation_service import (
    explain_customer_shap,
    load_explanation_dataset,
    prepare_individual_shap_data,
)
from frontend.customer_service import search_customer
from frontend.data_service import load_customer_snapshot
from src.data.database_import import get_import_table_counts
from src.utils.config import load_config


@pytest.fixture(scope="module")
def historical_dataset():
    """Restore the existing historical customer feature dataset."""
    return load_explanation_dataset()


@pytest.fixture(scope="module")
def customer_snapshot():
    """Load the existing PostgreSQL snapshot without modifying it."""
    import os

    if os.getenv("RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip("PostgreSQL integration tests are disabled")

    config = load_config()

    prediction_date = date.fromisoformat(
        str(config["features"]["prediction_date"])
    )

    database = create_database_manager()

    try:
        assert database.check_health()

        with database.engine.connect() as connection:
            before = get_import_table_counts(
                connection,
                "public",
            )

        customers, _ = load_customer_snapshot(
            database,
            prediction_date,
            config["dashboard"],
        )

        yield database, customers

        with database.engine.connect() as connection:
            after = get_import_table_counts(
                connection,
                "public",
            )

        assert before == after

        assert database.engine.pool.checkedout() == 0

    finally:
        database.dispose()


@pytest.fixture
def scored_customer(customer_snapshot):
    """Retrieve a verified scored historical customer."""
    database, customers = customer_snapshot

    customer = search_customer(
        database,
        customers,
        14096,
    )

    assert customer.status == "scored"
    assert customer.profile is not None

    return customer


def test_historical_inventory(historical_dataset):
    """Verify the historical customer inventory."""
    assert len(historical_dataset) == 5224
    assert historical_dataset["customer_id"].is_unique


@pytest.mark.parametrize(
    "customer_id",
    [13408, 14637, 16305, 14096, 14190,
     13151, 15151, 17374, 14095],
)
def test_individual_shap(
    customer_snapshot,
    historical_dataset,
    customer_id,
):
    """Verify individual contributions against stored predictions."""
    database, customers = customer_snapshot

    customer = search_customer(
        database,
        customers,
        customer_id,
    )

    result, table = explain_customer_shap(
        customer,
        historical_dataset,
    )

    assert result.customer_ids == (customer_id,)
    assert result.values.shape == (1, 60)
    assert len(table) == 60
    assert table["feature_name"].is_unique

    assert table["contribution_rank"].tolist() == list(
        range(1, 61)
    )

    assert np.isfinite(result.values).all()

    assert result.max_additivity_error <= 1e-6
    assert result.max_probability_error <= 1e-6

    assert result.probabilities[0] == pytest.approx(
        customer.profile["churn_probability"],
        abs=1e-10,
        rel=0,
    )

    assert result.reconstructed_probabilities[
        0
    ] == pytest.approx(
        customer.profile["churn_probability"],
        abs=1e-6,
        rel=0,
    )


@pytest.mark.parametrize(
    "customer_id",
    [12367, 18288],
)
def test_ineligible_customer(
    customer_snapshot,
    historical_dataset,
    customer_id,
):
    """Reject unscored and unknown customers."""
    database, customers = customer_snapshot

    customer = search_customer(
        database,
        customers,
        customer_id,
    )

    with pytest.raises(
        ValueError,
        match="A scored customer is required",
    ):
        explain_customer_shap(
            customer,
            historical_dataset,
        )


def test_missing_historical_row(
    scored_customer,
    historical_dataset,
):
    """Reject missing historical customer features."""
    dataset = historical_dataset.loc[
        historical_dataset["customer_id"].ne(
            scored_customer.customer_id
        )
    ].copy()

    with pytest.raises(
        ValueError,
        match="Expected exactly one historical",
    ):
        prepare_individual_shap_data(
            scored_customer,
            dataset,
        )


def test_duplicate_historical_row(
    scored_customer,
    historical_dataset,
):
    """Reject duplicated historical customer features."""
    row = historical_dataset.loc[
        historical_dataset["customer_id"].eq(
            scored_customer.customer_id
        )
    ]

    dataset = pd.concat(
        [historical_dataset, row],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Expected exactly one historical",
    ):
        prepare_individual_shap_data(
            scored_customer,
            dataset,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prediction_date", "2012-01-01"),
        ("prediction_horizon_days", 30),
        ("customer_id", 999999),
    ],
)
def test_snapshot_mismatch(
    scored_customer,
    historical_dataset,
    field,
    value,
):
    """Reject inconsistent prediction snapshot metadata."""
    profile = scored_customer.profile.copy()
    profile[field] = value

    customer = replace(
        scored_customer,
        profile=profile,
    )

    with pytest.raises(
        ValueError,
        match="Stored prediction does not match",
    ):
        prepare_individual_shap_data(
            customer,
            historical_dataset,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("churn_model_name", "random_forest"),
        ("churn_experiment_id", "incorrect"),
        ("churn_threshold", 0.75),
    ],
)
def test_model_provenance_mismatch(
    scored_customer,
    historical_dataset,
    field,
    value,
):
    """Reject inconsistent serving model metadata."""
    profile = scored_customer.profile.copy()
    profile[field] = value

    customer = replace(
        scored_customer,
        profile=profile,
    )

    with pytest.raises(
        ValueError,
        match="Stored churn model provenance mismatch",
    ):
        prepare_individual_shap_data(
            customer,
            historical_dataset,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("churn_probability", 0.1),
        ("churn_probability", -1.0),
        ("churn_probability", float("nan")),
        ("churn_class", 0),
    ],
)
def test_prediction_mismatch(
    scored_customer,
    historical_dataset,
    field,
    value,
):
    """Reject predictions that cannot be reproduced."""
    profile = scored_customer.profile.copy()
    profile[field] = value

    customer = replace(
        scored_customer,
        profile=profile,
    )

    with pytest.raises(
        ValueError,
        match="Stored churn prediction could not be reproduced",
    ):
        explain_customer_shap(
            customer,
            historical_dataset,
        )


def test_country_mismatch(
    scored_customer,
    historical_dataset,
):
    """Reject mismatched historical customer identity."""
    dataset = historical_dataset.copy(deep=True)

    dataset.loc[
        dataset["customer_id"].eq(
            scored_customer.customer_id
        ),
        "country",
    ] = "Invalid country"

    with pytest.raises(
        ValueError,
        match="Historical customer identity or date mismatch",
    ):
        prepare_individual_shap_data(
            scored_customer,
            dataset,
        )


def test_dataset_preservation(
    scored_customer,
    historical_dataset,
):
    """Ensure explanations do not modify historical features."""
    original = historical_dataset.copy(deep=True)

    explain_customer_shap(
        scored_customer,
        historical_dataset,
    )

    pd.testing.assert_frame_equal(
        original,
        historical_dataset,
    )


def test_required_artifact_exists():
    """Confirm the configured serving artifact directory exists."""
    from src.utils.config import get_project_path

    config = load_config()

    path = get_project_path(
        config["paths"]["model_artifacts"]
    )

    assert Path(path).is_dir()
