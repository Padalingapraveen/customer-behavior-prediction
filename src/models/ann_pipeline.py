
"""Official ANN churn model training pipeline."""

import json
import logging
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from src.models.ann_dataset import (
    load_ann_training_frames,
    prepare_ann_partitions,
    create_ann_partition,
)

from src.models.ann_batching import (
    build_training_loader,
    build_validation_loader,
)

from src.models.ann_model import build_ann
from src.models.ann_trainer import fit_ann

from src.models.ann_training import (
    build_loss_function,
    evaluate_ann,
)

from src.models.ann_cross_validation import (
    run_ann_cross_validation,
)

from src.models.ann_persistence import (
    get_ann_paths,
    save_ann_model,
    load_ann_model,
    save_ann_preprocessor,
    load_ann_preprocessor,
)

from src.models.ann_metadata import (
    build_ann_metadata,
    build_ann_experiment_record,
)

from src.models.ann_experiment_logger import (
    log_ann_experiment,
)

from src.models.ann_plots import (
    plot_ann_learning_curves,
    validate_training_history,
)

from src.models.preprocessing import get_model_inputs

from src.models.evaluation_persistence import (
    save_evaluation_csv,
    save_evaluation_json,
    save_evaluation_figure,
)

from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)

from src.utils.config import (
    load_config,
    get_project_path,
)

from src.utils.reproducibility import (
    configure_ann_runtime,
)


logger = logging.getLogger(__name__)


REQUIRED_ARTIFACTS = (
    "model",
    "preprocessor",
    "metadata",
    "experiment_log",
    "training_history",
    "learning_curves",
)


def get_ann_protected_paths() -> list[Path]:
    """Return historical files that must remain unchanged."""

    config = load_config()

    output = config["modeling"]["output"]

    processed = get_project_path(
        config["paths"]["processed_data"]
    )

    artifacts = get_project_path(
        config["paths"]["model_artifacts"]
    )

    return [
        processed / output["split_manifest"],
        artifacts / output["experiment_log"],
        artifacts / output["regression_experiment_log"],
    ]


def validate_output_paths(
    paths: dict[str, Path],
) -> None:
    """Reject invalid or already existing output artifacts."""

    destinations = []

    for name in REQUIRED_ARTIFACTS:

        if name not in paths:
            raise ValueError(
                f"Missing artifact destination: {name}"
            )

        path = Path(paths[name])

        if path.is_symlink():
            raise ValueError(
                f"Symbolic-link destination: {path}"
            )

        if path.exists():
            raise FileExistsError(
                f"Official ANN artifact already exists: {path}"
            )

        destinations.append(path.resolve())

    if len(set(destinations)) != len(destinations):
        raise ValueError(
            "Duplicate artifact destinations"
        )

    parents = {
        path.parent for path in destinations
    }

    if len(parents) != 1:
        raise ValueError(
            "ANN artifacts must share an output directory"
        )


def verify_ann_artifacts(
    paths: dict[str, Path],
) -> None:
    """Verify that all required artifacts exist and are nonempty."""

    for name in REQUIRED_ARTIFACTS:

        path = Path(paths[name])

        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Invalid ANN artifact: {name}"
            )

    if (
        paths["learning_curves"].read_bytes()[:8]
        != b"\x89PNG\r\n\x1a\n"
    ):
        raise RuntimeError(
            "Invalid learning curve PNG"
        )


def publish_ann_artifacts(
    staged_paths: dict[str, Path],
    output_paths: dict[str, Path],
) -> None:
    """Publish verified artifacts without replacing existing files."""

    verify_ann_artifacts(staged_paths)

    validate_output_paths(output_paths)

    published = []

    try:

        for name in REQUIRED_ARTIFACTS:

            destination = output_paths[name]

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Exclusive hard-link creation fails if the
            # destination already exists.
            os.link(
                staged_paths[name],
                destination,
            )

            published.append(destination)

        verify_ann_artifacts(output_paths)

    except Exception:

        for path in reversed(published):
            path.unlink(missing_ok=True)

        raise


def verify_saved_documentation(
    paths: dict[str, Path],
    metadata: dict[str, Any],
    history: pd.DataFrame,
    record: dict[str, Any],
) -> None:
    """Verify persisted metadata and experiment measurements."""

    restored_metadata = json.loads(
        paths["metadata"].read_text(
            encoding="utf-8"
        )
    )

    if restored_metadata != metadata:
        raise RuntimeError(
            "ANN metadata restoration mismatch"
        )

    restored_history = pd.read_csv(
        paths["training_history"],
        keep_default_na=False,
        float_precision="round_trip",
    )

    pd.testing.assert_frame_equal(
        restored_history,
        history.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10,
    )

    restored_log = pd.read_csv(
        paths["experiment_log"],
        dtype={
            "experiment_id": str,
            "timestamp": str,
            "model_name": str,
            "parameters": str,
            "artifact_path": str,
            "preprocessor_path": str,
        },
        keep_default_na=False,
        float_precision="round_trip",
    )

    expected_log = pd.DataFrame([record])

    pd.testing.assert_frame_equal(
        restored_log[expected_log.columns],
        expected_log,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10,
    )


def run_ann_pipeline(
    output_directory: Path | None = None,
) -> dict[str, Any]:
    """Train, document, verify and publish the official ANN."""

    config = load_config()

    seed = config["project"]["random_seed"]

    threshold = config["modeling"][
        "classification"
    ]["probability_threshold"]

    output_paths = get_ann_paths(output_directory)

    validate_output_paths(output_paths)

    protected_paths = get_ann_protected_paths()

    hashes = calculate_file_hashes(protected_paths)

    logger.info("Starting official ANN training pipeline")

    try:

        train, validation = load_ann_training_frames()

        logger.info(
            "Loaded %d training and %d validation customers",
            len(train),
            len(validation),
        )

        logger.info("Starting ANN cross-validation")

        cv_result = run_ann_cross_validation(
            training_frame=train
        )

        logger.info(
            "Mean cross-validation ROC-AUC: %.6f",
            cv_result.roc_auc_mean,
        )

        device = configure_ann_runtime(seed)

        data = prepare_ann_partitions(
            train,
            validation,
        )

        train_loader, sampler = build_training_loader(
            data.train,
            seed=seed,
        )

        validation_loader = build_validation_loader(
            data.validation
        )

        model = build_ann(
            data.train.input_dim
        ).to(device)

        logger.info("Training final ANN checkpoint")

        result = fit_ann(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            sampler=sampler,
            device=device,
        )

        validate_training_history(
            result.history,
            result.best_epoch,
        )

        output_parent = output_paths["model"].parent

        output_parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with TemporaryDirectory(
            prefix=".ann_staging_",
            dir=output_parent,
        ) as directory:

            staged_paths = get_ann_paths(
                Path(directory)
            )

            logger.info("Generating staged ANN artifacts")

            save_ann_model(
                result.model,
                staged_paths["model"],
                data.train.input_dim,
            )

            save_ann_preprocessor(
                data.preprocessor,
                staged_paths["preprocessor"],
            )

            metadata = build_ann_metadata(
                result=result,
                cv_result=cv_result,
                data=data,
                paths=output_paths,
            )

            record = build_ann_experiment_record(
                metadata
            )

            save_evaluation_json(
                metadata,
                staged_paths["metadata"],
            )

            log_ann_experiment(
                record,
                staged_paths["experiment_log"],
            )

            save_evaluation_csv(
                result.history,
                staged_paths["training_history"],
            )

            figure = plot_ann_learning_curves(
                result.history,
                result.best_epoch,
            )

            try:

                save_evaluation_figure(
                    figure,
                    staged_paths["learning_curves"],
                    dpi=200,
                )

            finally:

                figure.clear()

            verify_ann_artifacts(staged_paths)

            verify_saved_documentation(
                staged_paths,
                metadata,
                result.history,
                record,
            )

            logger.info(
                "Verifying restored model and preprocessor"
            )

            restored_model = load_ann_model(
                staged_paths["model"],
                data.train.input_dim,
            )

            restored_preprocessor = load_ann_preprocessor(
                staged_paths["preprocessor"]
            )

            X_validation, y_validation = get_model_inputs(
                validation
            )

            transformed = restored_preprocessor.transform(
                X_validation
            )

            restored_partition = create_ann_partition(
                transformed,
                y_validation,
                validation["customer_id"],
            )

            np.testing.assert_array_equal(
                restored_partition.features.numpy(),
                data.validation.features.numpy(),
            )

            if (
                restored_partition.customer_ids
                != data.validation.customer_ids
            ):
                raise RuntimeError(
                    "Restored customer ordering mismatch"
                )

            restored_loader = build_validation_loader(
                restored_partition
            )

            restored_result = evaluate_ann(
                model=restored_model,
                loader=restored_loader,
                criterion=build_loss_function(),
                device=device,
                threshold=threshold,
            )

            np.testing.assert_array_equal(
                restored_result.probabilities,
                result.validation.probabilities,
            )

            np.testing.assert_array_equal(
                restored_result.labels,
                result.validation.labels,
            )

            if (
                restored_result.metrics
                != result.validation.metrics
            ):
                raise RuntimeError(
                    "Restored ANN metric mismatch"
                )

            if not np.isclose(
                restored_result.loss,
                result.validation.loss,
                rtol=1e-7,
                atol=1e-8,
            ):
                raise RuntimeError(
                    "Restored ANN loss mismatch"
                )

            verify_file_integrity(hashes)

            logger.info(
                "Publishing verified ANN artifacts"
            )

            publish_ann_artifacts(
                staged_paths,
                output_paths,
            )

        logger.info(
            "Official ANN training completed successfully"
        )

        return metadata

    finally:

        verify_file_integrity(hashes)

        logger.info(
            "Historical file integrity verified"
        )


def main() -> None:
    """Execute the official ANN training pipeline."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    metadata = run_ann_pipeline()

    print("\n" + "=" * 70)
    print("OFFICIAL ANN TRAINING COMPLETED")
    print("=" * 70)

    print(
        "\nExperiment ID:",
        metadata["experiment_id"],
    )

    print("\nDATASET")

    for name, value in metadata["dataset"].items():
        print(f"{name}: {value}")

    print("\nTRAINING")

    for name, value in metadata["training"].items():
        print(f"{name}: {value}")

    print("\nVALIDATION METRICS")

    for name, value in metadata[
        "validation_metrics"
    ].items():
        print(f"{name}: {value}")

    print("\nCROSS-VALIDATION")

    cv = metadata["cross_validation"]

    for name in [
        "folds",
        "roc_auc_mean",
        "roc_auc_std",
        "recall_mean",
        "f1_mean",
        "cv_seconds",
    ]:
        print(f"{name}: {cv[name]}")

    print("\nPERFORMANCE TARGETS")

    for name, value in metadata[
        "performance_targets"
    ].items():
        print(f"{name}: {value}")

    print("\nGENERATED ARTIFACTS")

    paths = get_ann_paths()

    for name in REQUIRED_ARTIFACTS:

        path = paths[name]

        print(
            path,
            "|",
            path.stat().st_size,
            "bytes",
        )

    print("\nIndependent test evaluated: False")
    print("Selection status: provisional")
    print("\nSTEP 303 OFFICIAL TRAINING COMPLETED")


if __name__ == "__main__":
    main()
