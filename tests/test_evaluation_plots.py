
"""Tests for classical model evaluation visualizations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from matplotlib.figure import Figure

from src.models.evaluation_plots import (
    plot_actual_vs_predicted,
    plot_classification_comparison,
    plot_confusion_matrices,
    plot_regression_comparison,
    plot_regression_residuals,
    plot_roc_comparison,
    validate_plot_records,
    validate_prediction_arrays,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close generated figures after every test."""

    yield

    plt.close("all")


@pytest.fixture
def classification_records() -> pd.DataFrame:
    """Create representative classification metrics."""

    return pd.DataFrame({
        "model_name": ["lightgbm", "random_forest"],
        "accuracy": [0.8, 0.75],
        "precision": [0.8, 0.75],
        "recall": [0.8, 0.75],
        "f1_score": [0.8, 0.75],
        "roc_auc": [0.85, 0.81],
        "true_negatives": [40, 37],
        "false_positives": [10, 13],
        "false_negatives": [10, 12],
        "true_positives": [40, 38],
    })


@pytest.fixture
def regression_records() -> pd.DataFrame:
    """Create representative CLV regression metrics."""

    return pd.DataFrame({
        "experiment_id": [
            "baseline_001",
            "optimized_001",
        ],
        "mae": [500.0, 400.0],
        "rmse": [1000.0, 800.0],
        "r2": [0.42, 0.66],
    })


@pytest.fixture
def prediction_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Create representative CLV prediction arrays."""

    actual = np.array(
        [10, 50, 100, 200, 400],
        dtype=float,
    )

    predicted = np.array(
        [15, 40, 110, 190, 350],
        dtype=float,
    )

    return actual, predicted


def test_valid_plot_records(
    classification_records: pd.DataFrame,
) -> None:
    """Accept complete plot records."""

    validate_plot_records(
        classification_records,
        ["model_name", "roc_auc"],
    )


def test_empty_plot_records() -> None:
    """Reject empty plot records."""

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_plot_records(
            pd.DataFrame(),
            ["model_name"],
        )


def test_missing_plot_columns() -> None:
    """Reject missing visualization columns."""

    with pytest.raises(ValueError, match="Missing plot columns"):
        validate_plot_records(
            pd.DataFrame({"model_name": ["knn"]}),
            ["roc_auc"],
        )


def test_missing_plot_values(
    classification_records: pd.DataFrame,
) -> None:
    """Reject missing metric values."""

    classification_records.loc[0, "roc_auc"] = np.nan

    with pytest.raises(ValueError, match="Missing plot values"):
        validate_plot_records(
            classification_records,
            ["roc_auc"],
        )


def test_duplicate_plot_columns() -> None:
    """Reject repeated column names."""

    records = pd.DataFrame(
        [[1, 2]],
        columns=["value", "value"],
    )

    with pytest.raises(ValueError, match="Duplicate plot columns"):
        validate_plot_records(records, ["value"])


@pytest.mark.parametrize(
    "actual,predicted,message",
    [
        (
            np.array([]),
            np.array([]),
            "Invalid plot array lengths",
        ),
        (
            np.array([1, 2]),
            np.array([1]),
            "Invalid plot array lengths",
        ),
        (
            np.array([[1, 2]]),
            np.array([1, 2]),
            "one-dimensional",
        ),
        (
            np.array([1, np.nan]),
            np.array([1, 2]),
            "non-finite",
        ),
    ],
)
def test_invalid_prediction_arrays(
    actual: np.ndarray,
    predicted: np.ndarray,
    message: str,
) -> None:
    """Reject invalid prediction arrays."""

    with pytest.raises(ValueError, match=message):
        validate_prediction_arrays(actual, predicted)


def test_roc_comparison() -> None:
    """Generate ROC curves and random baseline."""

    actual = np.array([0, 0, 1, 1])

    probabilities = {
        "lightgbm": np.array([0.1, 0.3, 0.7, 0.9]),
        "knn": np.array([0.2, 0.6, 0.5, 0.8]),
    }

    fig = plot_roc_comparison(actual, probabilities)

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 3


def test_empty_probabilities() -> None:
    """Reject an empty probability collection."""

    with pytest.raises(ValueError, match="No classifier"):
        plot_roc_comparison(
            np.array([0, 1]),
            {},
        )


def test_roc_requires_both_classes() -> None:
    """Reject single-class ROC targets."""

    with pytest.raises(ValueError, match="both binary classes"):
        plot_roc_comparison(
            np.array([1, 1]),
            {"knn": np.array([0.6, 0.8])},
        )


def test_invalid_roc_probabilities() -> None:
    """Reject probabilities outside zero and one."""

    with pytest.raises(ValueError, match="Invalid ROC probabilities"):
        plot_roc_comparison(
            np.array([0, 1]),
            {"knn": np.array([0.2, 1.2])},
        )


def test_confusion_matrices(
    classification_records: pd.DataFrame,
) -> None:
    """Generate annotated confusion matrices."""

    fig = plot_confusion_matrices(
        classification_records
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
    assert len(fig.axes[0].texts) == 4


def test_invalid_confusion_counts(
    classification_records: pd.DataFrame,
) -> None:
    """Reject negative confusion matrix counts."""

    classification_records.loc[
        0, "true_negatives"
    ] = -1

    with pytest.raises(ValueError, match="Invalid confusion matrix"):
        plot_confusion_matrices(
            classification_records
        )


def test_duplicate_confusion_models(
    classification_records: pd.DataFrame,
) -> None:
    """Reject repeated classifier names."""

    classification_records["model_name"] = "knn"

    with pytest.raises(ValueError, match="Duplicate confusion"):
        plot_confusion_matrices(
            classification_records
        )


def test_classification_comparison(
    classification_records: pd.DataFrame,
) -> None:
    """Generate grouped classification metric bars."""

    fig = plot_classification_comparison(
        classification_records
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].patches) == 10


def test_invalid_classification_metrics(
    classification_records: pd.DataFrame,
) -> None:
    """Reject invalid classification metric ranges."""

    classification_records.loc[0, "recall"] = 1.2

    with pytest.raises(ValueError, match="Invalid classification"):
        plot_classification_comparison(
            classification_records
        )


def test_regression_comparison(
    regression_records: pd.DataFrame,
) -> None:
    """Generate MAE, RMSE and R-squared comparisons."""

    fig = plot_regression_comparison(
        regression_records
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 3


def test_invalid_regression_metrics(
    regression_records: pd.DataFrame,
) -> None:
    """Reject invalid regression metrics."""

    regression_records.loc[0, "mae"] = -10

    with pytest.raises(ValueError, match="Invalid regression"):
        plot_regression_comparison(
            regression_records
        )


def test_negative_r2_visualization(
    regression_records: pd.DataFrame,
) -> None:
    """Allow valid negative R-squared scores."""

    regression_records.loc[0, "r2"] = -0.5

    fig = plot_regression_comparison(
        regression_records
    )

    assert isinstance(fig, Figure)


def test_actual_vs_predicted(
    prediction_arrays: tuple,
) -> None:
    """Generate observed versus predicted CLV scatter."""

    actual, predicted = prediction_arrays

    fig = plot_actual_vs_predicted(
        actual,
        predicted,
        "Extra Trees",
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].collections) == 1
    assert len(fig.axes[0].lines) == 1


def test_constant_prediction_plot() -> None:
    """Support constant values without identical limits."""

    fig = plot_actual_vs_predicted(
        np.array([10, 10]),
        np.array([10, 10]),
        "Constant",
    )

    assert isinstance(fig, Figure)


def test_residual_analysis(
    prediction_arrays: tuple,
) -> None:
    """Generate residual scatter and distribution."""

    actual, predicted = prediction_arrays

    fig = plot_regression_residuals(
        actual,
        predicted,
        "Extra Trees",
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2

    plotted = fig.axes[0].collections[0].get_offsets()

    np.testing.assert_allclose(
        plotted[:, 1],
        actual - predicted,
    )


def test_figure_export(
    prediction_arrays: tuple,
    tmp_path,
) -> None:
    """Verify generated figures can be exported."""

    actual, predicted = prediction_arrays

    fig = plot_actual_vs_predicted(
        actual,
        predicted,
        "Extra Trees",
    )

    path = tmp_path / "clv_prediction.png"

    fig.savefig(path, dpi=100)

    assert path.is_file()
    assert path.stat().st_size > 0


def test_records_not_modified(
    classification_records: pd.DataFrame,
    regression_records: pd.DataFrame,
) -> None:
    """Ensure plotting preserves original experiment records."""

    original_classification = classification_records.copy(
        deep=True
    )

    original_regression = regression_records.copy(
        deep=True
    )

    plot_confusion_matrices(classification_records)

    plot_classification_comparison(classification_records)

    plot_regression_comparison(regression_records)

    pd.testing.assert_frame_equal(
        classification_records,
        original_classification,
    )

    pd.testing.assert_frame_equal(
        regression_records,
        original_regression,
    )
