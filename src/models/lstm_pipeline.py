
"""Official LSTM purchase timing training pipeline."""

import json
import logging
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.lstm_dataset import (
    LSTMDataset,
    LSTMRawData,
    LSTMPreparedData,
    load_lstm_raw_data,
    prepare_lstm_partitions,
)

from src.models.lstm_batching import build_lstm_loader

from src.models.lstm_model import (
    build_lstm,
    configure_lstm_runtime,
)

from src.models.lstm_trainer import (
    LSTMTrainingResult,
    fit_lstm,
)

from src.models.lstm_training import (
    build_loss_function,
    evaluate_lstm,
)

from src.models.lstm_cross_validation import (
    run_lstm_cross_validation,
)

from src.models.lstm_persistence import (
    get_lstm_paths,
    save_lstm_model,
    load_lstm_model,
    save_lstm_preprocessor,
    load_lstm_preprocessor,
)

from src.models.lstm_metadata import (
    build_lstm_metadata,
    build_lstm_experiment_record,
)

from src.models.lstm_experiment_logger import (
    LSTM_EXPERIMENT_COLUMNS,
    STRING_COLUMNS,
    log_lstm_experiment,
)

from src.models.lstm_plots import (
    plot_lstm_learning_curves,
    validate_training_history,
)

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


logger = logging.getLogger(__name__)


REQUIRED_ARTIFACTS = (
    "model",
    "preprocessor",
    "metadata",
    "experiment_log",
    "training_history",
    "learning_curves",
)


def get_lstm_protected_paths() -> list[Path]:
    """Return existing historical files that must remain unchanged."""

    config = load_config()

    output = config["modeling"]["output"]

    processed = get_project_path(
        config["paths"]["processed_data"]
    )

    artifacts = get_project_path(
        config["paths"]["model_artifacts"]
    )

    required = [
        processed / output["split_manifest"],
        artifacts / output["experiment_log"],
        artifacts / output["regression_experiment_log"],
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required historical file not found: {path}"
            )

    existing_artifacts = [
        path
        for path in artifacts.rglob("*")
        if path.is_file()
    ]

    protected = {
        path.resolve()
        for path in required + existing_artifacts
    }

    return sorted(protected)


def validate_output_paths(
    paths: dict[str, Path],
) -> None:
    """Reject invalid or existing artifact destinations."""

    if set(paths) != set(REQUIRED_ARTIFACTS):
        raise ValueError(
            "Invalid LSTM artifact destination schema."
        )

    suffixes = {
        "model": ".pt",
        "preprocessor": ".joblib",
        "metadata": ".json",
        "experiment_log": ".csv",
        "training_history": ".csv",
        "learning_curves": ".png",
    }

    destinations = []

    for name in REQUIRED_ARTIFACTS:

        path = Path(paths[name])

        if path.suffix != suffixes[name]:
            raise ValueError(
                f"Invalid artifact suffix: {name}"
            )

        if path.is_symlink():
            raise ValueError(
                f"Symbolic-link destination: {path}"
            )

        if path.exists():
            raise FileExistsError(
                f"Official LSTM artifact already exists: {path}"
            )

        for parent in path.parents:

            if parent.is_symlink():
                raise ValueError(
                    f"Symbolic-link parent: {parent}"
                )

            if parent.exists() and not parent.is_dir():
                raise ValueError(
                    f"Invalid artifact parent: {parent}"
                )

        destinations.append(path.resolve())

    if len(set(destinations)) != len(destinations):
        raise ValueError(
            "Duplicate artifact destinations."
        )

    parents = {
        path.parent
        for path in destinations
    }

    if len(parents) != 1:
        raise ValueError(
            "LSTM artifacts must share an output directory."
        )


def verify_lstm_artifacts(
    paths: dict[str, Path],
) -> None:
    """Verify the presence and basic integrity of all artifacts."""

    for name in REQUIRED_ARTIFACTS:

        path = Path(paths[name])

        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Invalid LSTM artifact: {name}"
            )

    with paths["learning_curves"].open("rb") as stream:

        signature = stream.read(8)

    if signature != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(
            "Invalid LSTM learning curve PNG."
        )


def publish_lstm_artifacts(
    staged_paths: dict[str, Path],
    output_paths: dict[str, Path],
    protected_hashes: dict[Path, str],
) -> None:
    """Publish verified artifacts without replacing existing files."""

    verify_lstm_artifacts(staged_paths)

    validate_output_paths(output_paths)

    published: list[Path] = []

    try:

        for name in REQUIRED_ARTIFACTS:

            destination = output_paths[name]

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Exclusive creation prevents accidental overwriting.
            os.link(
                staged_paths[name],
                destination,
            )

            published.append(destination)

        verify_lstm_artifacts(output_paths)

        staged_hashes = calculate_file_hashes(
            [
                staged_paths[name]
                for name in REQUIRED_ARTIFACTS
            ]
        )

        output_hashes = calculate_file_hashes(
            [
                output_paths[name]
                for name in REQUIRED_ARTIFACTS
            ]
        )

        for name in REQUIRED_ARTIFACTS:

            if (
                staged_hashes[staged_paths[name]]
                != output_hashes[output_paths[name]]
            ):
                raise RuntimeError(
                    f"Published artifact mismatch: {name}"
                )

        verify_file_integrity(protected_hashes)

    except BaseException:

        for path in reversed(published):
            path.unlink(missing_ok=True)

        raise


def verify_saved_documentation(
    paths: dict[str, Path],
    metadata: dict[str, Any],
    history: pd.DataFrame,
    record: dict[str, Any],
) -> None:
    """Verify persisted metadata, history and experiment records."""

    restored_metadata = json.loads(
        paths["metadata"].read_text(
            encoding="utf-8"
        )
    )

    if restored_metadata != metadata:
        raise RuntimeError(
            "LSTM metadata restoration mismatch."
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
            name: str
            for name in STRING_COLUMNS
        },
        keep_default_na=False,
        float_precision="round_trip",
    )

    if list(restored_log.columns) != LSTM_EXPERIMENT_COLUMNS:
        raise RuntimeError(
            "Restored experiment log schema mismatch."
        )

    expected_log = pd.DataFrame(
        [
            {
                name: record[name]
                for name in LSTM_EXPERIMENT_COLUMNS
            }
        ],
        columns=LSTM_EXPERIMENT_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        restored_log,
        expected_log,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10,
    )

    logger.info(
        "Metadata, training history and experiment log verified"
    )


def verify_restored_predictions(
    paths: dict[str, Path],
    raw: LSTMRawData,
    data: LSTMPreparedData,
    result: LSTMTrainingResult,
    device: torch.device,
) -> None:
    """Verify the restored preprocessing and inference pipeline."""

    restored_model = load_lstm_model(
        paths["model"],
        data.train.input_dim,
    ).to(device)

    restored_preprocessor = load_lstm_preprocessor(
        paths["preprocessor"]
    )

    for name in ("mean_", "scale_", "var_"):

        np.testing.assert_array_equal(
            getattr(
                restored_preprocessor.scaler,
                name,
            ),
            getattr(
                data.preprocessor.scaler,
                name,
            ),
        )

    if (
        restored_preprocessor.feature_names
        != data.preprocessor.feature_names
    ):
        raise RuntimeError(
            "Restored feature ordering mismatch."
        )

    if (
        restored_preprocessor.training_customers_
        != len(data.train)
    ):
        raise RuntimeError(
            "Restored training customer count mismatch."
        )

    if (
        restored_preprocessor.training_events_
        != data.preprocessor.training_events_
    ):
        raise RuntimeError(
            "Restored training event count mismatch."
        )

    transformed = restored_preprocessor.transform(
        raw.validation_sequences
    )

    restored_dataset = LSTMDataset(
        transformed,
        raw.validation_targets,
    )

    if (
        restored_dataset.customer_ids
        != data.validation.customer_ids
    ):
        raise RuntimeError(
            "Restored validation customer ordering mismatch."
        )

    np.testing.assert_array_equal(
        restored_dataset.targets.numpy(),
        data.validation.targets.numpy(),
    )

    for index in range(len(restored_dataset)):

        restored_sequence = restored_dataset.sequences[index]

        original_sequence = data.validation.sequences[index]

        torch.testing.assert_close(
            restored_sequence,
            original_sequence,
            rtol=0,
            atol=0,
        )

    restored_loader = build_lstm_loader(
        restored_dataset,
        training=False,
    )

    restored_result = evaluate_lstm(
        model=restored_model,
        loader=restored_loader,
        criterion=build_loss_function(),
        device=device,
    )

    if (
        restored_result.customer_ids
        != result.validation.customer_ids
    ):
        raise RuntimeError(
            "Restored prediction customer alignment mismatch."
        )

    np.testing.assert_array_equal(
        restored_result.targets,
        result.validation.targets,
    )

    np.testing.assert_array_equal(
        restored_result.predictions,
        result.validation.predictions,
    )

    if (
        restored_result.metrics
        != result.validation.metrics
    ):
        raise RuntimeError(
            "Restored LSTM metric mismatch."
        )

    if not np.isclose(
        restored_result.loss,
        result.validation.loss,
        rtol=1e-7,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Restored LSTM validation loss mismatch."
        )

    logger.info(
        "Restored preprocessing and predictions verified "
        "for %d validation customers",
        len(restored_dataset),
    )


def run_lstm_pipeline(
    output_directory: Path | None = None,
) -> dict[str, Any]:
    """Train, document, verify and publish the official LSTM."""

    config = load_config()

    seed = config["project"]["random_seed"]

    output_paths = get_lstm_paths(
        output_directory
    )

    validate_output_paths(output_paths)

    protected_paths = get_lstm_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    logger.info(
        "Starting official LSTM training pipeline"
    )

    logger.info(
        "Protecting %d historical files",
        len(protected_paths),
    )

    try:

        raw = load_lstm_raw_data()

        logger.info(
            "Loaded %d training and %d validation customers",
            len(raw.train_sequences),
            len(raw.validation_sequences),
        )

        logger.info(
            "Starting training-only LSTM cross-validation"
        )

        cv_result = run_lstm_cross_validation(
            sequences=raw.train_sequences,
            targets=raw.train_targets,
        )

        logger.info(
            "Cross-validation MAE: %.6f +/- %.6f days",
            cv_result.mae_mean,
            cv_result.mae_std,
        )

        device = configure_lstm_runtime(seed)

        data = prepare_lstm_partitions(raw)

        train_loader = build_lstm_loader(
            data.train,
            training=True,
            seed=seed,
        )

        validation_loader = build_lstm_loader(
            data.validation,
            training=False,
            seed=seed,
        )

        model = build_lstm(
            data.train.input_dim
        ).to(device)

        logger.info(
            "Training official LSTM checkpoint"
        )

        result = fit_lstm(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            device=device,
        )

        validate_training_history(
            result.history,
            result.best_epoch,
        )

        logger.info(
            "Restored epoch %d with validation MAE %.6f",
            result.best_epoch,
            result.best_score,
        )

        output_parent = output_paths["model"].parent

        output_parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with TemporaryDirectory(
            prefix=".lstm_staging_",
            dir=output_parent,
        ) as directory:

            staged_paths = get_lstm_paths(
                Path(directory)
            )

            logger.info(
                "Generating staged LSTM artifacts"
            )

            save_lstm_model(
                result.model,
                staged_paths["model"],
                data.train.input_dim,
            )

            save_lstm_preprocessor(
                data.preprocessor,
                staged_paths["preprocessor"],
            )

            metadata = build_lstm_metadata(
                result=result,
                cv_result=cv_result,
                data=data,
                paths=output_paths,
            )

            record = build_lstm_experiment_record(
                metadata
            )

            save_evaluation_json(
                metadata,
                staged_paths["metadata"],
            )

            log_lstm_experiment(
                record,
                staged_paths["experiment_log"],
            )

            save_evaluation_csv(
                result.history,
                staged_paths["training_history"],
            )

            figure = plot_lstm_learning_curves(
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

            verify_lstm_artifacts(
                staged_paths
            )

            verify_saved_documentation(
                paths=staged_paths,
                metadata=metadata,
                history=result.history,
                record=record,
            )

            verify_restored_predictions(
                paths=staged_paths,
                raw=raw,
                data=data,
                result=result,
                device=device,
            )

            verify_file_integrity(
                protected_hashes
            )

            logger.info(
                "Publishing verified LSTM artifacts"
            )

            publish_lstm_artifacts(
                staged_paths=staged_paths,
                output_paths=output_paths,
                protected_hashes=protected_hashes,
            )

        logger.info(
            "Official LSTM training completed successfully"
        )

        return metadata

    finally:

        verify_file_integrity(
            protected_hashes
        )

        logger.info(
            "Historical file integrity verified"
        )


def main() -> None:
    """Execute and report the official LSTM experiment."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    metadata = run_lstm_pipeline()

    print("\n" + "=" * 80)
    print("OFFICIAL LSTM TRAINING COMPLETED")
    print("=" * 80)

    print(
        "\nExperiment ID:",
        metadata["experiment_id"],
    )

    for section in (
        "dataset",
        "architecture",
        "training",
        "validation_metrics",
    ):

        print(
            "\n" + section.upper().replace("_", " ")
        )

        for name, value in metadata[section].items():

            print(f"{name}: {value}")

    print("\nCROSS-VALIDATION")

    cv = metadata["cross_validation"]

    for name in (
        "folds",
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "rmse_std",
        "r2_mean",
        "r2_std",
        "cv_seconds",
    ):

        print(f"{name}: {cv[name]}")

    print("\nOUT-OF-FOLD METRICS")

    for name, value in cv["oof_metrics"].items():

        print(f"{name}: {value}")

    print("\nCROSS-VALIDATION FOLD RESULTS")

    print(
        pd.DataFrame(
            cv["fold_results"]
        ).to_string(index=False)
    )

    print("\nVALIDATION BASELINE COMPARISON")

    comparison = pd.DataFrame(
        metadata["baseline_comparison"]
    ).T

    print(comparison.to_string())

    print("\nVALIDATION MAE IMPROVEMENT")

    for name, value in metadata[
        "baseline_improvement_pct"
    ].items():

        print(f"Against {name}: {value:.4f}%")

    print("\nOUT-OF-FOLD BASELINE COMPARISON")

    print(
        pd.DataFrame(
            cv["baseline_oof_metrics"]
        ).T.to_string()
    )

    print("\nOUT-OF-FOLD MAE IMPROVEMENT")

    for name, value in cv[
        "baseline_improvement_pct"
    ].items():

        print(f"Against {name}: {value:.4f}%")

    print("\nPERFORMANCE TARGETS")

    for name, value in metadata[
        "performance_targets"
    ].items():

        print(f"{name}: {value}")

    print("\nGENERATED ARTIFACTS")

    paths = get_lstm_paths()

    for name in REQUIRED_ARTIFACTS:

        path = paths[name]

        print(
            f"{name}: {path.name} | "
            f"{path.stat().st_size:,} bytes"
        )

    print("\nMODEL LIMITATIONS")

    for limitation in metadata["limitations"]:

        print(f"- {limitation}")

    print(
        "\nIndependent test evaluated:",
        metadata["independent_test_evaluated"],
    )

    print(
        "Selection status:",
        metadata["selection_status"],
    )

    print("\nSTEP 320 OFFICIAL TRAINING COMPLETED")


if __name__ == "__main__":
    main()
