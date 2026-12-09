
"""Tests for evaluation artifact persistence."""

import json
from pathlib import Path
from typing import Iterator

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.models.evaluation_persistence import (
    save_evaluation_csv,
    save_evaluation_figure,
    save_evaluation_json,
    temporary_destination,
    validate_destination,
)


@pytest.fixture
def records() -> pd.DataFrame:
    """Create representative evaluation records."""

    return pd.DataFrame({
        "rank": [1, 2],
        "experiment_id": ["001", "002"],
        "model_name": ["lightgbm", "random_forest"],
        "roc_auc": [0.810311, 0.806755],
        "recall": [0.841871, 0.839644],
        "all_targets_met": [True, True],
    })


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Create and clean up a representative figure."""

    fig, ax = plt.subplots()

    ax.plot(
        [0, 1, 2],
        [0, 2, 4],
    )

    yield fig

    plt.close(fig)


def test_valid_destination(
    tmp_path: Path,
) -> None:
    """Accept a valid destination."""

    validate_destination(
        tmp_path / "comparison.csv",
        ".csv",
    )


def test_invalid_extension(
    tmp_path: Path,
) -> None:
    """Reject incorrect file extensions."""

    with pytest.raises(
        ValueError,
        match="Expected",
    ):
        validate_destination(
            tmp_path / "comparison.txt",
            ".csv",
        )


def test_directory_destination(
    tmp_path: Path,
) -> None:
    """Reject a directory used as a file destination."""

    path = tmp_path / "comparison.csv"

    path.mkdir()

    with pytest.raises(
        ValueError,
        match="not a file",
    ):
        validate_destination(
            path,
            ".csv",
        )


def test_save_csv(
    tmp_path: Path,
    records: pd.DataFrame,
) -> None:
    """Save and restore evaluation records."""

    path = tmp_path / "evaluation" / "comparison.csv"

    result = save_evaluation_csv(
        records,
        path,
    )

    assert result == path
    assert path.is_file()

    restored = pd.read_csv(
        path,
        dtype={"experiment_id": str},
    )

    pd.testing.assert_frame_equal(
        records,
        restored,
    )


def test_csv_preserves_inputs(
    tmp_path: Path,
    records: pd.DataFrame,
) -> None:
    """Ensure CSV persistence does not modify inputs."""

    original = records.copy(deep=True)

    save_evaluation_csv(
        records,
        tmp_path / "comparison.csv",
    )

    pd.testing.assert_frame_equal(
        records,
        original,
    )


def test_empty_csv(
    tmp_path: Path,
) -> None:
    """Reject empty evaluation records."""

    with pytest.raises(
        ValueError,
        match="empty",
    ):
        save_evaluation_csv(
            pd.DataFrame(),
            tmp_path / "comparison.csv",
        )


def test_duplicate_csv_columns(
    tmp_path: Path,
) -> None:
    """Reject duplicate evaluation columns."""

    records = pd.DataFrame(
        [[1, 2]],
        columns=["rank", "rank"],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        save_evaluation_csv(
            records,
            tmp_path / "comparison.csv",
        )


def test_csv_missing_values(
    tmp_path: Path,
    records: pd.DataFrame,
) -> None:
    """Reject missing evaluation values."""

    records.loc[0, "roc_auc"] = np.nan

    with pytest.raises(
        ValueError,
        match="missing",
    ):
        save_evaluation_csv(
            records,
            tmp_path / "comparison.csv",
        )


@pytest.mark.parametrize(
    "value",
    [np.inf, -np.inf],
)
def test_csv_non_finite_values(
    tmp_path: Path,
    records: pd.DataFrame,
    value: float,
) -> None:
    """Reject infinite evaluation values."""

    records.loc[0, "roc_auc"] = value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        save_evaluation_csv(
            records,
            tmp_path / "comparison.csv",
        )


def test_save_json(
    tmp_path: Path,
) -> None:
    """Save and restore nested selection metadata."""

    metadata = {
        "model_name": "lightgbm",
        "selection_status": "provisional",
        "metrics": {
            "roc_auc": 0.810311,
            "recall": 0.841871,
        },
        "independent_test_evaluated": False,
    }

    path = tmp_path / "evaluation" / "selection.json"

    result = save_evaluation_json(
        metadata,
        path,
    )

    assert result == path

    restored = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert restored == metadata


def test_empty_json(
    tmp_path: Path,
) -> None:
    """Reject empty metadata."""

    with pytest.raises(
        ValueError,
        match="non-empty",
    ):
        save_evaluation_json(
            {},
            tmp_path / "selection.json",
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_json_non_finite_values(
    tmp_path: Path,
    value: float,
) -> None:
    """Reject invalid JSON numerical values."""

    path = tmp_path / "selection.json"

    with pytest.raises(ValueError):

        save_evaluation_json(
            {"metric": value},
            path,
        )

    assert not path.exists()


def test_json_invalid_type(
    tmp_path: Path,
) -> None:
    """Reject non-serializable metadata."""

    with pytest.raises(TypeError):

        save_evaluation_json(
            {"unsupported": object()},
            tmp_path / "selection.json",
        )


def test_preserve_existing_json(
    tmp_path: Path,
) -> None:
    """Preserve valid metadata when a replacement fails."""

    path = tmp_path / "selection.json"

    save_evaluation_json(
        {"model": "lightgbm"},
        path,
    )

    original = path.read_bytes()

    with pytest.raises(ValueError):

        save_evaluation_json(
            {"metric": np.nan},
            path,
        )

    assert path.read_bytes() == original


def test_replace_existing_json(
    tmp_path: Path,
) -> None:
    """Replace metadata after a successful verification."""

    path = tmp_path / "selection.json"

    save_evaluation_json(
        {"version": 1},
        path,
    )

    save_evaluation_json(
        {"version": 2},
        path,
    )

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == {"version": 2}


def test_save_figure(
    tmp_path: Path,
    figure: Figure,
) -> None:
    """Save and restore a readable PNG figure."""

    path = tmp_path / "figures" / "comparison.png"

    result = save_evaluation_figure(
        figure,
        path,
        dpi=100,
    )

    assert result == path
    assert path.stat().st_size > 0

    image = mpimg.imread(path)

    assert image.size > 0
    assert np.isfinite(image).all()


def test_empty_figure(
    tmp_path: Path,
) -> None:
    """Reject a figure without axes."""

    fig = plt.figure()

    try:
        with pytest.raises(
            ValueError,
            match="empty",
        ):
            save_evaluation_figure(
                fig,
                tmp_path / "empty.png",
            )

    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "dpi",
    [0, -100, 1.5, True],
)
def test_invalid_dpi(
    tmp_path: Path,
    figure: Figure,
    dpi: int,
) -> None:
    """Reject invalid figure resolution settings."""

    with pytest.raises(
        ValueError,
        match="positive integer",
    ):
        save_evaluation_figure(
            figure,
            tmp_path / "comparison.png",
            dpi=dpi,
        )


def test_temporary_file_cleanup(
    tmp_path: Path,
) -> None:
    """Remove temporary files after a failed write."""

    path = tmp_path / "comparison.csv"

    with pytest.raises(
        RuntimeError,
        match="Simulated failure",
    ):
        with temporary_destination(path) as temporary:

            temporary.write_text(
                "temporary content",
                encoding="utf-8",
            )

            raise RuntimeError(
                "Simulated failure"
            )

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_failed_write_preserves_destination(
    tmp_path: Path,
) -> None:
    """Preserve an existing file after a temporary write fails."""

    path = tmp_path / "comparison.csv"

    path.write_text(
        "original content",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError):

        with temporary_destination(path) as temporary:

            temporary.write_text(
                "replacement content",
                encoding="utf-8",
            )

            raise RuntimeError(
                "Verification failed"
            )

    assert path.read_text(
        encoding="utf-8"
    ) == "original content"

    assert list(tmp_path.iterdir()) == [path]


def test_empty_temporary_file(
    tmp_path: Path,
) -> None:
    """Prevent publication of empty artifacts."""

    path = tmp_path / "comparison.csv"

    with pytest.raises(
        RuntimeError,
        match="empty",
    ):
        with temporary_destination(path):
            pass

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []
