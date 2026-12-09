
"""Unit tests for LSTM learning curve visualizations."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.models.evaluation_persistence import save_evaluation_figure
from src.models.lstm_plots import (
    plot_lstm_learning_curves,
    validate_training_history,
)


@pytest.fixture
def history() -> pd.DataFrame:
    """Create deterministic synthetic training history."""

    return pd.DataFrame({
        "epoch": [1, 2, 3, 4, 5],
        "training_loss": [21.0, 20.0, 19.0, 18.0, 17.0],
        "validation_loss": [21.0, 20.0, 19.0, 19.5, 20.0],
        "mae": [22.0, 21.0, 20.0, 20.5, 21.0],
        "rmse": [26.0, 25.0, 24.0, 24.5, 25.0],
        "r2": [-0.1, 0.0, 0.14, 0.1, 0.05],
        "best_mae": [22.0, 21.0, 20.0, 20.0, 20.0],
        "patience_counter": [0, 0, 0, 1, 2],
    })


def test_valid_training_history(history):
    validate_training_history(history, 3)


def test_negative_r2_allowed(history):
    history.loc[0, "r2"] = -2.0

    validate_training_history(history, 3)


def test_invalid_history_type():
    with pytest.raises(TypeError):
        validate_training_history([], 1)


def test_empty_history():
    with pytest.raises(ValueError):
        validate_training_history(pd.DataFrame(), 1)


@pytest.mark.parametrize(
    "column",
    [
        "epoch",
        "training_loss",
        "validation_loss",
        "mae",
        "rmse",
        "r2",
        "best_mae",
        "patience_counter",
    ],
)
def test_missing_history_column(history, column):
    invalid = history.drop(columns=[column])

    with pytest.raises(ValueError):
        validate_training_history(invalid, 3)


def test_duplicate_history_columns(history):
    invalid = pd.concat(
        [history, history[["mae"]]],
        axis=1,
    )

    with pytest.raises(ValueError):
        validate_training_history(invalid, 3)


def test_invalid_epoch_order(history):
    history["epoch"] = [1, 3, 2, 4, 5]

    with pytest.raises(ValueError):
        validate_training_history(history, 3)


@pytest.mark.parametrize("epoch", [0, -1, 6, True, 2.5])
def test_invalid_best_epoch(history, epoch):
    with pytest.raises(ValueError):
        validate_training_history(history, epoch)


@pytest.mark.parametrize(
    "column,value",
    [
        ("training_loss", -1.0),
        ("validation_loss", np.nan),
        ("mae", np.inf),
        ("rmse", -1.0),
        ("r2", 1.1),
        ("r2", np.nan),
        ("patience_counter", -1),
        ("patience_counter", 0.5),
        ("best_mae", -1.0),
    ],
)
def test_invalid_history_values(history, column, value):
    history[column] = history[column].astype(float)
    history.loc[0, column] = value

    with pytest.raises(ValueError):
        validate_training_history(history, 3)


def test_incorrect_best_mae_history(history):
    history.loc[4, "best_mae"] = 22.0

    with pytest.raises(AssertionError):
        validate_training_history(history, 3)


def test_best_epoch_score_mismatch(history):
    with pytest.raises(ValueError):
        validate_training_history(history, 2)


def test_create_learning_curves(history):
    figure = plot_lstm_learning_curves(history, 3)

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 4

    figure.clear()


def test_panel_titles(history):
    figure = plot_lstm_learning_curves(history, 3)

    assert [axis.get_title() for axis in figure.axes] == [
        "A. Training and validation loss",
        "B. Validation MAE",
        "C. Validation RMSE",
        "D. Early stopping progress",
    ]

    figure.clear()


def test_checkpoint_marker(history):
    figure = plot_lstm_learning_curves(history, 3)

    for axis in figure.axes:
        markers = [
            line
            for line in axis.lines
            if line.get_label() == "Restored epoch: 3"
        ]

        assert len(markers) == 1

        np.testing.assert_array_equal(
            markers[0].get_xdata(),
            [3, 3],
        )

    figure.clear()


def test_plot_does_not_modify_history(history):
    original = history.copy(deep=True)

    figure = plot_lstm_learning_curves(history, 3)

    pd.testing.assert_frame_equal(
        history,
        original,
    )

    figure.clear()


def test_save_learning_curves(history, tmp_path):
    path = tmp_path / "learning_curves.png"

    figure = plot_lstm_learning_curves(history, 3)

    try:
        assert save_evaluation_figure(
            figure,
            path,
        ) == path

        assert path.is_file()
        assert path.stat().st_size > 0

        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    finally:
        figure.clear()


def test_single_epoch_history(history):
    single = history.iloc[:1].copy()

    figure = plot_lstm_learning_curves(single, 1)

    assert len(figure.axes) == 4

    figure.clear()
