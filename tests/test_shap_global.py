"""Tests for global SHAP importance and visualizations."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scipy.special import expit

from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.explainability.shap_global import (
    calculate_global_importance,
    get_display_names,
    get_max_display,
    plot_shap_importance,
    plot_shap_summary,
    validate_global_result,
    validate_plot_path,
    verify_png,
)


@pytest.fixture
def explanation() -> ShapExplanationResult:
    """Create a deterministic explanation fixture."""

    values = np.array([
        [0.4, -0.2, 0.0],
        [-0.6, 0.2, 0.0],
        [0.2, -0.2, 0.0],
    ])

    baseline = np.full(3, 0.3)

    raw = baseline + values.sum(axis=1)

    probabilities = expit(raw)

    return ShapExplanationResult(
        customer_ids=(1001, 1002, 1003),
        feature_names=(
            "numeric__recency_days",
            "numeric__frequency",
            "country__country_India",
        ),
        values=values,
        base_values=baseline,
        feature_values=np.array([
            [10.0, 4.0, 1.0],
            [50.0, 2.0, 0.0],
            [20.0, 5.0, 1.0],
        ]),
        raw_scores=raw,
        probabilities=probabilities,
        reconstructed_raw_scores=raw.copy(),
        reconstructed_probabilities=(
            probabilities.copy()
        ),
        max_additivity_error=0.0,
        max_probability_error=0.0,
    )


def test_valid_result(
    explanation: ShapExplanationResult,
) -> None:
    """Accept valid explanation data."""

    validate_global_result(explanation)


def test_invalid_result() -> None:
    """Reject unsupported explanation objects."""

    with pytest.raises(TypeError):
        validate_global_result(None)


def test_global_importance(
    explanation: ShapExplanationResult,
) -> None:
    """Verify importance values and ranking."""

    importance = calculate_global_importance(
        explanation
    )

    assert importance.shape == (3, 13)

    assert importance["rank"].tolist() == [
        1, 2, 3
    ]

    assert importance["feature"].tolist() == list(
        explanation.feature_names
    )

    np.testing.assert_allclose(
        importance["mean_absolute_shap"],
        [0.4, 0.2, 0.0],
    )

    np.testing.assert_allclose(
        importance["importance_share_pct"],
        [100 * 2 / 3, 100 / 3, 0],
    )

    assert importance[
        "importance_share_pct"
    ].sum() == pytest.approx(100.0)


def test_contribution_counts(
    explanation: ShapExplanationResult,
) -> None:
    """Verify positive, negative and zero counts."""

    importance = calculate_global_importance(
        explanation
    )

    assert importance[
        "positive_count"
    ].tolist() == [2, 1, 0]

    assert importance[
        "negative_count"
    ].tolist() == [1, 2, 0]

    assert importance[
        "zero_count"
    ].tolist() == [0, 0, 3]

    np.testing.assert_allclose(
        importance["nonzero_rate"],
        [1.0, 1.0, 0.0],
    )


def test_zero_importance(
    explanation: ShapExplanationResult,
) -> None:
    """Handle a model with zero feature contributions."""

    result = replace(
        explanation,
        values=np.zeros((3, 3)),
    )

    importance = calculate_global_importance(
        result
    )

    assert (
        importance["mean_absolute_shap"] == 0
    ).all()

    assert (
        importance["importance_share_pct"] == 0
    ).all()

    assert (
        importance["cumulative_importance_pct"] == 0
    ).all()


def test_deterministic_tie_breaking(
    explanation: ShapExplanationResult,
) -> None:
    """Sort equally important features alphabetically."""

    result = replace(
        explanation,
        values=np.ones((3, 3)),
    )

    importance = calculate_global_importance(
        result
    )

    assert importance["feature"].tolist() == sorted(
        explanation.feature_names
    )


def test_input_not_modified(
    explanation: ShapExplanationResult,
) -> None:
    """Ensure importance calculation preserves SHAP data."""

    before = explanation.values.copy()

    calculate_global_importance(explanation)

    np.testing.assert_array_equal(
        explanation.values,
        before,
    )


@pytest.mark.parametrize(
    "customer_ids",
    [
        (),
        (1001, 1001, 1003),
        (1001, 1002),
    ],
)
def test_invalid_customers(
    explanation: ShapExplanationResult,
    customer_ids: tuple,
) -> None:
    """Reject invalid customer alignment."""

    with pytest.raises(ValueError):

        validate_global_result(
            replace(
                explanation,
                customer_ids=customer_ids,
            )
        )


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("a", "a", "b"),
        ("a", "", "c"),
        ("a", 10, "c"),
        ("a", "b"),
    ],
)
def test_invalid_feature_names(
    explanation: ShapExplanationResult,
    names: tuple,
) -> None:
    """Reject invalid feature metadata."""

    with pytest.raises(ValueError):

        validate_global_result(
            replace(
                explanation,
                feature_names=names,
            )
        )


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((2, 3)),
        np.zeros((3, 2)),
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
        np.full((3, 3), "invalid"),
        [[1, 2, 3]],
    ],
)
def test_invalid_values(
    explanation: ShapExplanationResult,
    values: object,
) -> None:
    """Reject invalid SHAP contribution matrices."""

    with pytest.raises(ValueError):

        validate_global_result(
            replace(
                explanation,
                values=values,
            )
        )


def test_invalid_feature_values(
    explanation: ShapExplanationResult,
) -> None:
    """Reject invalid transformed feature values."""

    with pytest.raises(ValueError):

        validate_global_result(
            replace(
                explanation,
                feature_values=np.full(
                    (3, 3),
                    np.nan,
                ),
            )
        )


@pytest.mark.parametrize(
    "count,display,expected",
    [
        (60, 20, 20),
        (3, 20, 3),
        (10, 5, 5),
        (1, 1, 1),
    ],
)
def test_max_display(
    count: int,
    display: int,
    expected: int,
) -> None:
    """Resolve valid plot display limits."""

    assert get_max_display(
        count,
        display,
    ) == expected


def test_configured_max_display() -> None:
    """Read the configured display limit."""

    assert get_max_display(60) == 20


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 2.5, "20"],
)
def test_invalid_max_display(
    value: object,
) -> None:
    """Reject invalid display limits."""

    with pytest.raises(ValueError):
        get_max_display(60, value)


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 2.5],
)
def test_invalid_feature_count(
    value: object,
) -> None:
    """Reject invalid feature counts."""

    with pytest.raises(ValueError):
        get_max_display(value, 20)


def test_display_names() -> None:
    """Generate readable feature labels."""

    assert get_display_names((
        "numeric__frequency",
        "country__country_United Kingdom",
        "other_feature",
    )) == [
        "frequency",
        "Country: United Kingdom",
        "other_feature",
    ]


def test_duplicate_display_names() -> None:
    """Reject ambiguous display labels."""

    with pytest.raises(ValueError):

        get_display_names((
            "numeric__frequency",
            "frequency",
        ))


def test_invalid_plot_extension(
    tmp_path: Path,
) -> None:
    """Require PNG plot destinations."""

    with pytest.raises(ValueError):

        validate_plot_path(
            tmp_path / "plot.jpg"
        )


def test_existing_plot(
    tmp_path: Path,
) -> None:
    """Prevent accidental plot replacement."""

    path = tmp_path / "plot.png"

    path.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        validate_plot_path(path)

    assert path.read_bytes() == b"existing"


def test_missing_png(
    tmp_path: Path,
) -> None:
    """Reject missing plot artifacts."""

    with pytest.raises(RuntimeError):
        verify_png(tmp_path / "missing.png")


def test_invalid_png(
    tmp_path: Path,
) -> None:
    """Reject malformed PNG artifacts."""

    path = tmp_path / "invalid.png"

    path.write_bytes(b"invalid")

    with pytest.raises(RuntimeError):
        verify_png(path)


def test_empty_png(
    tmp_path: Path,
) -> None:
    """Reject a PNG containing only its signature."""

    path = tmp_path / "empty.png"

    path.write_bytes(b"\x89PNG\r\n\x1a\n")

    with pytest.raises(RuntimeError):
        verify_png(path)


def test_summary_plot(
    explanation: ShapExplanationResult,
    tmp_path: Path,
) -> None:
    """Generate a valid SHAP summary plot."""

    path = tmp_path / "summary.png"

    result = plot_shap_summary(
        explanation,
        path,
        max_display=3,
    )

    assert result == path
    assert path.stat().st_size > 1000

    verify_png(path)


def test_importance_plot(
    explanation: ShapExplanationResult,
    tmp_path: Path,
) -> None:
    """Generate a valid SHAP importance plot."""

    path = tmp_path / "importance.png"

    result = plot_shap_importance(
        explanation,
        path,
        max_display=3,
    )

    assert result == path
    assert path.stat().st_size > 1000

    verify_png(path)


def test_summary_plot_failure(
    explanation: ShapExplanationResult,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean up after a failed summary plot."""

    def fail(*args, **kwargs) -> None:
        """Simulate a plotting failure."""

        raise RuntimeError("Plot failure")

    monkeypatch.setattr(
        "src.explainability.shap_global.shap.summary_plot",
        fail,
    )

    path = tmp_path / "failed.png"

    with pytest.raises(RuntimeError):
        plot_shap_summary(
            explanation,
            path,
        )

    assert not path.exists()


def test_importance_plot_failure(
    explanation: ShapExplanationResult,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean up after a failed importance plot."""

    def fail(*args, **kwargs) -> None:
        """Simulate a plotting failure."""

        raise RuntimeError("Plot failure")

    monkeypatch.setattr(
        "matplotlib.figure.Figure.savefig",
        fail,
    )

    path = tmp_path / "failed.png"

    with pytest.raises(RuntimeError):
        plot_shap_importance(
            explanation,
            path,
        )

    assert not path.exists()