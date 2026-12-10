"""Tests for customer-level SHAP explanations and force plots."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit, logit

from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.explainability.shap_local import (
    LOCAL_COLUMNS,
    build_local_explanations,
    get_customer_index,
    save_customer_force_plot,
    save_representative_force_plots,
    validate_local_table,
)


@pytest.fixture
def explanation() -> ShapExplanationResult:
    """Create consistent synthetic customer explanations."""

    probabilities = np.array([
        0.12,
        0.90,
        0.49,
        0.55,
        0.30,
    ])

    raw = logit(probabilities)

    baseline = np.full(5, 0.3)

    contributions = np.column_stack((
        raw - baseline - 0.1,
        np.full(5, 0.1),
        np.zeros(5),
    ))

    return ShapExplanationResult(
        customer_ids=(
            1001, 1002, 1003, 1004, 1005
        ),
        feature_names=(
            "numeric__recency_days",
            "numeric__frequency",
            "numeric__return_rate",
        ),
        values=contributions,
        base_values=baseline,
        feature_values=np.array([
            [10.0, 5.0, 0.0],
            [90.0, 1.0, 0.1],
            [40.0, 3.0, 0.0],
            [50.0, 2.0, 0.2],
            [20.0, 4.0, 0.0],
        ]),
        raw_scores=raw,
        probabilities=probabilities,
        reconstructed_raw_scores=raw.copy(),
        reconstructed_probabilities=expit(raw),
        max_additivity_error=0.0,
        max_probability_error=0.0,
    )


def test_customer_index(explanation) -> None:
    """Resolve a valid customer."""

    assert get_customer_index(
        explanation,
        1003,
    ) == 2


@pytest.mark.parametrize(
    "customer_id",
    [
        0,
        -1,
        True,
        1001.5,
        "1001",
        None,
        9999,
        2**63,
    ],
)
def test_invalid_customer(
    explanation,
    customer_id,
) -> None:
    """Reject invalid or unavailable customers."""

    with pytest.raises(ValueError):

        get_customer_index(
            explanation,
            customer_id,
        )


def test_all_customers(explanation) -> None:
    """Generate complete local explanation records."""

    table = build_local_explanations(
        explanation
    )

    assert table.shape == (15, 12)

    assert tuple(table.columns) == LOCAL_COLUMNS

    assert table["customer_id"].nunique() == 5

    assert not table.duplicated(
        ["customer_id", "feature_index"]
    ).any()


def test_single_customer(explanation) -> None:
    """Generate explanations for one customer."""

    table = build_local_explanations(
        explanation,
        1001,
    )

    assert table.shape == (3, 12)

    assert table["customer_id"].unique().tolist() == [
        1001
    ]


def test_contribution_directions(
    explanation,
) -> None:
    """Identify positive, negative and neutral contributions."""

    table = build_local_explanations(
        explanation,
        1001,
    )

    assert set(table["direction"]) == {
        "increases_risk",
        "decreases_risk",
        "neutral",
    }


def test_contribution_ranking(
    explanation,
) -> None:
    """Rank contributions by absolute magnitude."""

    table = build_local_explanations(
        explanation,
        1001,
    )

    assert table["contribution_rank"].tolist() == [
        1, 2, 3
    ]

    assert table[
        "absolute_shap_value"
    ].is_monotonic_decreasing


def test_probability_reconstruction(
    explanation,
) -> None:
    """Reconstruct all original customer probabilities."""

    table = build_local_explanations(
        explanation
    )

    for customer_id, group in table.groupby(
        "customer_id"
    ):

        index = get_customer_index(
            explanation,
            customer_id,
        )

        raw = (
            group["base_value"].iloc[0]
            + group["shap_value"].sum()
        )

        np.testing.assert_allclose(
            expit(raw),
            explanation.probabilities[index],
            atol=1e-12,
        )


def test_integer_schema(explanation) -> None:
    """Preserve integer identifier and ranking columns."""

    table = build_local_explanations(
        explanation
    )

    for column in (
        "customer_id",
        "feature_index",
        "contribution_rank",
    ):

        assert table[column].dtype == np.int64


@pytest.mark.parametrize(
    "column,value",
    [
        ("feature_name", "invalid_feature"),
        ("feature_value", 99999.0),
        ("shap_value", 99999.0),
        ("absolute_shap_value", -1.0),
        ("direction", "invalid_direction"),
        ("base_value", 99999.0),
        ("raw_score", 99999.0),
        ("churn_probability", 0.99),
        ("reconstructed_probability", 0.99),
        ("feature_index", 99),
        ("contribution_rank", 99),
        ("customer_id", 9999),
        ("shap_value", np.nan),
        ("shap_value", np.inf),
    ],
)
def test_invalid_local_values(
    explanation,
    column,
    value,
) -> None:
    """Reject corrupted local explanation records."""

    table = build_local_explanations(
        explanation
    )

    table.loc[0, column] = value

    with pytest.raises(ValueError):

        validate_local_table(
            table,
            explanation,
            explanation.customer_ids,
        )


def test_invalid_schema(explanation) -> None:
    """Reject missing explanation columns."""

    table = build_local_explanations(
        explanation
    ).drop(columns="direction")

    with pytest.raises(ValueError):

        validate_local_table(
            table,
            explanation,
            explanation.customer_ids,
        )


def test_missing_record(explanation) -> None:
    """Reject incomplete explanation coverage."""

    table = build_local_explanations(
        explanation
    ).iloc[:-1]

    with pytest.raises(ValueError):

        validate_local_table(
            table,
            explanation,
            explanation.customer_ids,
        )


def test_duplicate_record(explanation) -> None:
    """Reject duplicate customer-feature records."""

    table = build_local_explanations(
        explanation
    )

    table.iloc[1] = table.iloc[0]

    with pytest.raises(ValueError):

        validate_local_table(
            table,
            explanation,
            explanation.customer_ids,
        )


def test_invalid_integer_dtype(
    explanation,
) -> None:
    """Reject floating-point customer identifiers."""

    table = build_local_explanations(
        explanation
    )

    table["customer_id"] = (
        table["customer_id"].astype(float)
    )

    with pytest.raises(ValueError):

        validate_local_table(
            table,
            explanation,
            explanation.customer_ids,
        )


def test_deterministic_output(
    explanation,
) -> None:
    """Produce identical local explanation tables."""

    first = build_local_explanations(
        explanation
    )

    second = build_local_explanations(
        explanation
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_csv_roundtrip(
    explanation,
    tmp_path: Path,
) -> None:
    """Preserve local explanations during CSV serialization."""

    table = build_local_explanations(
        explanation
    )

    path = tmp_path / "customer_values.csv"

    table.to_csv(
        path,
        index=False,
    )

    restored = pd.read_csv(
        path,
        float_precision="round_trip",
    )

    pd.testing.assert_frame_equal(
        table,
        restored,
        check_dtype=True,
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )

    validate_local_table(
        restored,
        explanation,
        explanation.customer_ids,
    )


def test_force_plot(
    explanation,
    tmp_path: Path,
) -> None:
    """Generate a standalone interactive force plot."""

    path = save_customer_force_plot(
        explanation,
        1001,
        tmp_path / "force.html",
    )

    assert path.is_file()

    assert path.stat().st_size > 0

    content = path.read_text(
        encoding="utf-8"
    )

    assert "<html" in content.lower()

    assert "SHAP" in content


def test_invalid_force_extension(
    explanation,
    tmp_path: Path,
) -> None:
    """Reject unsupported force plot destinations."""

    with pytest.raises(ValueError):

        save_customer_force_plot(
            explanation,
            1001,
            tmp_path / "force.png",
        )


def test_prevent_overwrite(
    explanation,
    tmp_path: Path,
) -> None:
    """Preserve existing force plot artifacts."""

    path = tmp_path / "force.html"

    path.write_text(
        "protected",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):

        save_customer_force_plot(
            explanation,
            1001,
            path,
        )

    assert path.read_text(
        encoding="utf-8"
    ) == "protected"


def test_representative_force_plots(
    explanation,
    tmp_path: Path,
) -> None:
    """Generate all three representative force plots."""

    paths = save_representative_force_plots(
        explanation,
        0.5,
        tmp_path,
    )

    assert set(paths) == {
        "low_risk",
        "high_risk",
        "borderline",
    }

    assert len(set(paths.values())) == 3

    assert all(
        path.is_file()
        and path.stat().st_size > 0
        for path in paths.values()
    )


def test_representative_overwrite(
    explanation,
    tmp_path: Path,
) -> None:
    """Prevent repeated publication to the same directory."""

    paths = save_representative_force_plots(
        explanation,
        0.5,
        tmp_path,
    )

    before = {
        key: path.read_bytes()
        for key, path in paths.items()
    }

    with pytest.raises(FileExistsError):

        save_representative_force_plots(
            explanation,
            0.5,
            tmp_path,
        )

    for key, path in paths.items():

        assert path.read_bytes() == before[key]


def test_force_plot_failure_cleanup(
    explanation,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Remove incomplete HTML after serialization failure."""

    import shap

    def fail_save(
        filename,
        *args,
        **kwargs,
    ) -> None:

        Path(filename).write_text(
            "incomplete",
            encoding="utf-8",
        )

        raise RuntimeError(
            "Simulated serialization failure"
        )

    monkeypatch.setattr(
        shap,
        "save_html",
        fail_save,
    )

    path = tmp_path / "failed.html"

    with pytest.raises(RuntimeError):

        save_customer_force_plot(
            explanation,
            1001,
            path,
        )

    assert not path.exists()


def test_group_failure_cleanup(
    explanation,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Rollback earlier plots if group generation fails."""

    from src.explainability import shap_local

    original = shap_local.save_customer_force_plot

    def fail_second(
        result,
        customer_id,
        path,
    ):

        if customer_id == 1002:

            raise RuntimeError(
                "Simulated group failure"
            )

        return original(
            result,
            customer_id,
            path,
        )

    monkeypatch.setattr(
        shap_local,
        "save_customer_force_plot",
        fail_second,
    )

    with pytest.raises(RuntimeError):

        save_representative_force_plots(
            explanation,
            0.5,
            tmp_path,
        )

    assert not list(
        tmp_path.glob("*.html")
    )


def test_input_preservation(
    explanation,
    tmp_path: Path,
) -> None:
    """Ensure local explanations do not modify SHAP arrays."""

    values = explanation.values.copy()

    features = explanation.feature_values.copy()

    build_local_explanations(
        explanation
    )

    save_customer_force_plot(
        explanation,
        1001,
        tmp_path / "force.html",
    )

    np.testing.assert_array_equal(
        explanation.values,
        values,
    )

    np.testing.assert_array_equal(
        explanation.feature_values,
        features,
    )