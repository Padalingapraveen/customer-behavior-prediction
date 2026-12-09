
"""Tests for the automated classical evaluation pipeline."""

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
    validate_output_name,
    get_evaluation_paths,
    run_evaluation,
)


@pytest.fixture(scope="module")
def evaluation_result(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Execute the actual evaluation pipeline once."""

    directory = tmp_path_factory.mktemp(
        "classical_evaluation"
    )

    return run_evaluation(
        output_directory=directory
    )


def test_calculate_file_hashes(
    tmp_path: Path,
) -> None:
    """Calculate a correct SHA-256 fingerprint."""

    path = tmp_path / "original.txt"

    content = b"original experiment"

    path.write_bytes(content)

    result = calculate_file_hashes(
        [path]
    )

    assert result[path] == (
        hashlib.sha256(content).hexdigest()
    )


def test_missing_protected_file(
    tmp_path: Path,
) -> None:
    """Reject missing protected files."""

    with pytest.raises(
        FileNotFoundError,
        match="Protected file not found",
    ):

        calculate_file_hashes(
            [tmp_path / "missing.txt"]
        )


def test_unchanged_file_integrity(
    tmp_path: Path,
) -> None:
    """Accept unchanged original files."""

    path = tmp_path / "original.txt"

    path.write_text(
        "original",
        encoding="utf-8",
    )

    hashes = calculate_file_hashes(
        [path]
    )

    verify_file_integrity(hashes)


def test_changed_file_integrity(
    tmp_path: Path,
) -> None:
    """Detect unexpected file modifications."""

    path = tmp_path / "original.txt"

    path.write_text(
        "original",
        encoding="utf-8",
    )

    hashes = calculate_file_hashes(
        [path]
    )

    path.write_text(
        "modified",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeError,
        match="Protected files changed",
    ):

        verify_file_integrity(hashes)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "..",
        "../outside.csv",
        "folder/file.csv",
        "folder\\file.csv",
        "C:\\file.csv",
    ],
)
def test_invalid_output_names(
    name: str,
) -> None:
    """Reject unsafe configured output names."""

    with pytest.raises(
        ValueError,
        match="Invalid evaluation output name",
    ):

        validate_output_name(name)


def test_invalid_output_extension() -> None:
    """Reject incorrect output extensions."""

    with pytest.raises(
        ValueError,
        match="extension",
    ):

        validate_output_name(
            "comparison.txt",
            ".csv",
        )


def test_configured_output_paths(
    tmp_path: Path,
) -> None:
    """Resolve nine distinct configured output paths."""

    paths = get_evaluation_paths(
        tmp_path
    )

    assert len(paths) == 9

    assert len(
        set(paths.values())
    ) == 9

    assert all(
        path.is_relative_to(tmp_path)
        for path in paths.values()
    )

    assert paths[
        "classification_csv"
    ].suffix == ".csv"

    assert paths[
        "selection_json"
    ].suffix == ".json"


def test_all_artifacts_created(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify all nine evaluation files exist."""

    paths = evaluation_result["paths"]

    assert len(paths) == 9

    for path in paths.values():

        assert path.is_file()

        assert path.stat().st_size > 0


def test_classification_ranking(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify the actual saved classifier ranking."""

    records = pd.read_csv(
        evaluation_result["paths"][
            "classification_csv"
        ]
    )

    assert len(records) == 6

    assert records["rank"].tolist() == (
        list(range(1, 7))
    )

    assert records.iloc[0][
        "model_name"
    ] == "lightgbm"

    assert records[
        "roc_auc"
    ].is_monotonic_decreasing

    assert records[
        "all_targets_met"
    ].sum() == 4


def test_regression_ranking(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify the actual saved regression ranking."""

    records = pd.read_csv(
        evaluation_result["paths"][
            "regression_csv"
        ]
    )

    assert len(records) == 2

    assert records["rank"].tolist() == [1, 2]

    assert records["r2"].is_monotonic_decreasing

    assert records.iloc[0]["r2"] >= 0.60


def test_saved_selection_metadata(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify persisted model selection metadata."""

    path = evaluation_result["paths"][
        "selection_json"
    ]

    metadata = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    assert metadata == evaluation_result[
        "metadata"
    ]

    assert metadata[
        "selection_status"
    ] == "provisional"

    assert metadata[
        "selected_classifier"
    ]["model_name"] == "lightgbm"

    assert metadata[
        "selected_regressor"
    ]["parameters"]["algorithm"] == (
        "ExtraTreesRegressor"
    )


def test_validation_partition_only(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify that independent test evaluation is deferred."""

    metadata = evaluation_result["metadata"]

    assert metadata[
        "evaluation_partition"
    ] == "validation"

    assert metadata[
        "validation_customers"
    ] == 784

    assert not metadata[
        "independent_test_evaluated"
    ]


def test_verified_predictions(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify all eight saved model experiments."""

    classification = evaluation_result[
        "verified_classification"
    ]

    regression = evaluation_result[
        "verified_regression"
    ]

    assert len(classification) == 6

    assert len(regression) == 2

    assert classification["verified"].all()

    assert regression["verified"].all()


def test_all_figures_readable(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify the six generated PNG figures."""

    paths = [
        path
        for path in evaluation_result["paths"].values()
        if path.suffix == ".png"
    ]

    assert len(paths) == 6

    for path in paths:

        image = mpimg.imread(path)

        assert image.size > 0

        assert np.isfinite(image).all()


def test_protected_file_count(
    evaluation_result: dict[str, Any],
) -> None:
    """Verify the expected protected experiment files."""

    assert evaluation_result[
        "protected_files"
    ] == 11


def test_no_unexpected_output_files(
    evaluation_result: dict[str, Any],
) -> None:
    """Ensure temporary writes do not leave extra files."""

    paths = evaluation_result["paths"]

    root = paths["selection_json"].parent

    actual = {
        path
        for path in root.rglob("*")
        if path.is_file()
    }

    assert actual == set(paths.values())


def test_figure_resource_cleanup(
    evaluation_result: dict[str, Any],
) -> None:
    """Ensure evaluation figures are properly closed."""

    assert len(
        evaluation_result["paths"]
    ) == 9

    assert plt.get_fignums() == []
