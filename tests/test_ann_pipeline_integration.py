"""Integration tests for the official ANN training pipeline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.ann_persistence import get_ann_paths
from src.models.ann_pipeline import (
    REQUIRED_ARTIFACTS,
    get_ann_protected_paths,
    run_ann_pipeline,
    verify_ann_artifacts,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


@pytest.fixture(scope="module")
def integration_result(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict:
    """Execute the real ANN pipeline in an isolated directory."""

    output_directory = (
        tmp_path_factory.mktemp("ann_integration")
        / "artifacts"
    )

    official_paths = get_ann_paths()

    protected = get_ann_protected_paths()

    protected.extend(
        path
        for path in official_paths.values()
        if path.is_file()
    )

    hashes = calculate_file_hashes(protected)

    try:

        metadata = run_ann_pipeline(
            output_directory=output_directory
        )

        paths = get_ann_paths(output_directory)

        verify_ann_artifacts(paths)

        yield_result = {
            "metadata": metadata,
            "paths": paths,
            "directory": output_directory,
            "protected_hashes": hashes,
        }

        return yield_result

    finally:

        verify_file_integrity(hashes)


def test_integration_artifact_availability(
    integration_result: dict,
) -> None:
    """Verify all six required artifacts were published."""

    paths = integration_result["paths"]

    for name in REQUIRED_ARTIFACTS:

        path = paths[name]

        assert path.is_file()

        assert path.stat().st_size > 0

        assert not path.is_symlink()


def test_integration_metadata_restoration(
    integration_result: dict,
) -> None:
    """Verify persisted metadata matches the pipeline result."""

    paths = integration_result["paths"]

    metadata = integration_result["metadata"]

    restored = json.loads(
        paths["metadata"].read_text(
            encoding="utf-8"
        )
    )

    assert restored == metadata

    assert restored["model_name"] == "ann"

    assert restored["framework"] == "pytorch"

    assert restored["selection_status"] == "provisional"

    assert restored["evaluation_partition"] == "validation"

    assert restored["independent_test_evaluated"] is False


def test_integration_dataset_consistency(
    integration_result: dict,
) -> None:
    """Verify the established customer partition sizes."""

    dataset = integration_result["metadata"]["dataset"]

    assert dataset["training_customers"] == 3656

    assert dataset["validation_customers"] == 784

    assert dataset["input_dim"] > 0


def test_integration_training_history(
    integration_result: dict,
) -> None:
    """Verify complete and finite training measurements."""

    metadata = integration_result["metadata"]

    paths = integration_result["paths"]

    history = pd.read_csv(
        paths["training_history"],
        float_precision="round_trip",
    )

    training = metadata["training"]

    assert len(history) == training["epochs_completed"]

    assert history["epoch"].tolist() == list(
        range(1, len(history) + 1)
    )

    assert np.isfinite(
        history["training_loss"]
    ).all()

    assert np.isfinite(
        history["validation_loss"]
    ).all()

    assert history["training_loss"].ge(0).all()

    assert history["validation_loss"].ge(0).all()

    best_epoch = training["best_epoch"]

    assert 1 <= best_epoch <= len(history)

    best_row = history.loc[
        history["epoch"] == best_epoch
    ].iloc[0]

    assert np.isclose(
        best_row["roc_auc"],
        training["best_score"],
    )

    assert np.isclose(
        history["roc_auc"].max(),
        training["best_score"],
    )


def test_integration_cross_validation(
    integration_result: dict,
) -> None:
    """Verify five-fold cross-validation documentation."""

    cv = integration_result["metadata"][
        "cross_validation"
    ]

    assert cv["folds"] == 5

    assert len(cv["fold_results"]) == 5

    assert 0 <= cv["roc_auc_mean"] <= 1

    assert 0 <= cv["roc_auc_std"] <= 1

    assert 0 <= cv["recall_mean"] <= 1

    assert 0 <= cv["f1_mean"] <= 1

    folds = pd.DataFrame(cv["fold_results"])

    assert folds["fold"].nunique() == 5

    assert folds[
        "outer_evaluation_customers"
    ].sum() == 3656

    assert np.isclose(
        folds["roc_auc"].mean(),
        cv["roc_auc_mean"],
    )

    assert np.isclose(
        folds["roc_auc"].std(ddof=0),
        cv["roc_auc_std"],
    )


def test_integration_validation_metrics(
    integration_result: dict,
) -> None:
    """Verify classification metrics and customer counts."""

    metadata = integration_result["metadata"]

    metrics = metadata["validation_metrics"]

    for name in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ):

        assert np.isfinite(metrics[name])

        assert 0 <= metrics[name] <= 1

    confusion_total = sum(
        metrics[name]
        for name in (
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        )
    )

    assert confusion_total == 784

    assert metrics["threshold"] == 0.5

    assert np.isclose(
        metrics["roc_auc"],
        metadata["training"]["best_score"],
    )


def test_integration_experiment_log(
    integration_result: dict,
) -> None:
    """Verify the experiment log matches saved metadata."""

    paths = integration_result["paths"]

    metadata = integration_result["metadata"]

    records = pd.read_csv(
        paths["experiment_log"],
        float_precision="round_trip",
    )

    assert len(records) == 1

    record = records.iloc[0]

    assert record["experiment_id"] == (
        metadata["experiment_id"]
    )

    assert record["model_name"] == "ann"

    assert int(record["training_customers"]) == 3656

    assert int(record["validation_customers"]) == 784

    assert int(record["cv_folds"]) == 5

    assert np.isclose(
        record["roc_auc"],
        metadata["validation_metrics"]["roc_auc"],
    )

    assert np.isclose(
        record["recall"],
        metadata["validation_metrics"]["recall"],
    )


def test_integration_learning_curves(
    integration_result: dict,
) -> None:
    """Verify the learning curve image format."""

    path = integration_result["paths"][
        "learning_curves"
    ]

    assert path.suffix == ".png"

    assert path.read_bytes()[:8] == (
        b"\x89PNG\r\n\x1a\n"
    )


def test_integration_staging_cleanup(
    integration_result: dict,
) -> None:
    """Ensure temporary staging directories were removed."""

    directory: Path = integration_result["directory"]

    assert not list(
        directory.glob(".ann_staging_*")
    )


def test_integration_overwrite_protection(
    integration_result: dict,
) -> None:
    """Reject repeated execution against published artifacts."""

    directory = integration_result["directory"]

    paths = integration_result["paths"]

    hashes = calculate_file_hashes(
        [
            paths[name]
            for name in REQUIRED_ARTIFACTS
        ]
    )

    with pytest.raises(
        FileExistsError,
        match="Official ANN artifact already exists",
    ):

        run_ann_pipeline(
            output_directory=directory
        )

    verify_file_integrity(hashes)


def test_integration_historical_integrity(
    integration_result: dict,
) -> None:
    """Ensure official historical artifacts remain unchanged."""

    verify_file_integrity(
        integration_result["protected_hashes"]
    )