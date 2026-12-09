
"""Tests for ANN training history and learning curves."""

import pandas as pd
import pytest

from matplotlib.figure import Figure

from src.models.ann_plots import (
    plot_ann_learning_curves,
    resolve_metric_column,
    validate_training_history,
)
from src.models.evaluation_persistence import (
    save_evaluation_figure,
)


@pytest.fixture
def history() -> pd.DataFrame:
    """Create a synthetic three-epoch training history."""

    return pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "training_loss": [0.6, 0.55, 0.5],
            "validation_loss": [0.55, 0.52, 0.54],
            "roc_auc": [0.79, 0.82, 0.81],
            "recall": [0.75, 0.82, 0.8],
            "patience_counter": [0, 0, 1],
        }
    )


def test_valid_history(history) -> None:

    validate_training_history(history, 2)


def test_resolve_unprefixed_metric(history) -> None:

    assert resolve_metric_column(
        history, "roc_auc"
    ) == "roc_auc"


def test_resolve_prefixed_metric(history) -> None:

    history = history.rename(
        columns={"roc_auc": "validation_roc_auc"}
    )

    assert resolve_metric_column(
        history, "roc_auc"
    ) == "validation_roc_auc"


def test_missing_metric(history) -> None:

    with pytest.raises(ValueError):
        resolve_metric_column(history, "unknown")


def test_invalid_history_type() -> None:

    with pytest.raises(TypeError):
        validate_training_history([], 1)


def test_empty_history() -> None:

    with pytest.raises(ValueError):
        validate_training_history(pd.DataFrame(), 1)


def test_missing_history_column(history) -> None:

    history = history.drop(
        columns=["training_loss"]
    )

    with pytest.raises(ValueError):
        validate_training_history(history, 2)


def test_duplicate_history_columns(history) -> None:

    history = pd.concat(
        [history, history[["epoch"]]],
        axis=1,
    )

    with pytest.raises(ValueError):
        validate_training_history(history, 2)


@pytest.mark.parametrize(
    "epoch",
    [0, -1, 4, True, 1.5],
)
def test_invalid_best_epoch(history, epoch) -> None:

    with pytest.raises(ValueError):
        validate_training_history(history, epoch)


def test_nonconsecutive_epochs(history) -> None:

    history["epoch"] = [1, 3, 4]

    with pytest.raises(ValueError):
        validate_training_history(history, 2)


@pytest.mark.parametrize(
    "column,value",
    [
        ("training_loss", -1.0),
        ("validation_loss", float("nan")),
        ("patience_counter", -1),
        ("patience_counter", 0.5),
        ("roc_auc", 1.2),
        ("recall", -0.1),
        ("recall", float("inf")),
    ],
)
def test_invalid_history_values(
    history,
    column,
    value,
) -> None:

    history[column] = history[column].astype(float)

    history.loc[0, column] = value

    with pytest.raises(ValueError):
        validate_training_history(history, 2)


def test_learning_curve_figure(history) -> None:

    figure = plot_ann_learning_curves(
        history,
        best_epoch=2,
    )

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 4

    figure.clear()


def test_best_epoch_marker(history) -> None:

    figure = plot_ann_learning_curves(history, 2)

    for axis in figure.axes:

        labels = [
            line.get_label()
            for line in axis.lines
        ]

        assert "Restored epoch: 2" in labels

    figure.clear()


def test_plot_does_not_modify_history(history) -> None:

    original = history.copy(deep=True)

    figure = plot_ann_learning_curves(history, 2)

    pd.testing.assert_frame_equal(
        history,
        original,
    )

    figure.clear()


def test_prefixed_validation_metrics(history) -> None:

    history = history.rename(
        columns={
            "roc_auc": "validation_roc_auc",
            "recall": "validation_recall",
        }
    )

    figure = plot_ann_learning_curves(history, 2)

    assert len(figure.axes) == 4

    figure.clear()


def test_save_learning_curves(
    history,
    tmp_path,
) -> None:

    figure = plot_ann_learning_curves(history, 2)

    path = tmp_path / "ann_learning_curves.png"

    save_evaluation_figure(
        figure,
        path,
        dpi=100,
    )

    assert path.is_file()
    assert path.stat().st_size > 0

    assert path.read_bytes()[:8] == (
        b"\x89PNG\r\n\x1a\n"
    )

    figure.clear()
