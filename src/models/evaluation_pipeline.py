
"""Run reproducible classical model evaluation."""

import hashlib
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.data.interim_loader import load_interim_dataset

from src.models.dataset import load_model_dataset

from src.models.ensemble_pipeline import (
    verify_split_manifest,
)

from src.models.evaluation import (
    load_experiment_records,
    rank_classification_models,
    rank_regression_models,
)

from src.models.evaluation_persistence import (
    save_evaluation_csv,
    save_evaluation_json,
    save_evaluation_figure,
)

from src.models.evaluation_plots import (
    plot_roc_comparison,
    plot_confusion_matrices,
    plot_classification_comparison,
    plot_regression_comparison,
    plot_actual_vs_predicted,
    plot_regression_residuals,
)

from src.models.model_selection import (
    build_selection_metadata,
)

from src.models.prediction_verification import (
    verify_saved_classifiers,
    verify_saved_regressors,
)

from src.models.preprocessing import (
    attach_customer_country,
    get_model_inputs,
)

from src.models.regression_dataset import (
    get_regression_inputs,
)

from src.models.splitter import split_dataset

from src.utils.config import (
    load_config,
    get_project_path,
)

from src.utils.logger import (
    configure_logging,
    get_logger,
)


logger = get_logger(__name__)


def calculate_file_hashes(
    paths: list[Path],
) -> dict[Path, str]:
    """Calculate SHA-256 hashes for protected files."""

    hashes = {}

    for path in paths:

        if not path.is_file():
            raise FileNotFoundError(
                f"Protected file not found: {path}"
            )

        digest = hashlib.sha256()

        with path.open("rb") as stream:

            for chunk in iter(
                lambda: stream.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        hashes[path] = digest.hexdigest()

    return hashes


def verify_file_integrity(
    expected: dict[Path, str],
) -> None:
    """Verify that protected files remain unchanged."""

    actual = calculate_file_hashes(
        list(expected)
    )

    if actual != expected:

        changed = [
            str(path)
            for path in expected
            if expected[path] != actual[path]
        ]

        raise RuntimeError(
            f"Protected files changed: {changed}"
        )

    logger.info(
        "Protected file integrity verified: %d files",
        len(expected),
    )


def validate_output_name(
    name: str,
    suffix: str = "",
) -> str:
    """Validate a configured output filename or directory."""

    if (
        not isinstance(name, str)
        or not name.strip()
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ":" in name
        or Path(name).name != name
    ):
        raise ValueError(
            f"Invalid evaluation output name: {name}"
        )

    if suffix and Path(name).suffix.lower() != suffix:

        raise ValueError(
            f"Invalid evaluation output extension: {name}"
        )

    return name


def get_evaluation_paths(
    output_directory: Path | None = None,
) -> dict[str, Path]:
    """Resolve configured evaluation artifact paths."""

    config = load_config()

    evaluation = config["modeling"]["evaluation"]

    artifact_directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    directory_name = validate_output_name(
        evaluation["directory"]
    )

    root = (
        output_directory
        if output_directory is not None
        else artifact_directory / directory_name
    )

    figure_directory = root / validate_output_name(
        evaluation["figure_directory"]
    )

    outputs = evaluation["output"]

    figures = evaluation["figures"]

    paths = {
        "classification_csv": root / validate_output_name(
            outputs["classification_comparison"],
            ".csv",
        ),
        "regression_csv": root / validate_output_name(
            outputs["regression_comparison"],
            ".csv",
        ),
        "selection_json": root / validate_output_name(
            outputs["selection_metadata"],
            ".json",
        ),
    }

    figure_keys = (
        "roc_comparison",
        "confusion_matrices",
        "classification_comparison",
        "regression_comparison",
        "actual_vs_predicted",
        "residual_analysis",
    )

    for key in figure_keys:

        paths[key] = (
            figure_directory
            / validate_output_name(
                figures[key],
                ".png",
            )
        )

    resolved = [
        path.resolve()
        for path in paths.values()
    ]

    if len(set(resolved)) != len(paths):

        raise ValueError(
            "Duplicate evaluation output paths"
        )

    if any(
        not path.is_relative_to(root.resolve())
        for path in resolved
    ):
        raise ValueError(
            "Evaluation output escapes its directory"
        )

    return paths


def get_protected_files(
    classification: pd.DataFrame,
    regression: pd.DataFrame,
) -> list[Path]:
    """Identify original experiment and model files."""

    config = load_config()

    artifact_directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    processed_directory = get_project_path(
        config["paths"]["processed_data"]
    )

    output = config["modeling"]["output"]

    paths = [
        processed_directory / output["split_manifest"],
        artifact_directory / output["experiment_log"],
        artifact_directory / output["regression_experiment_log"],
    ]

    for records in (classification, regression):

        paths.extend(
            artifact_directory / filename
            for filename in records["artifact_path"]
        )

    return list(dict.fromkeys(paths))


def run_evaluation(
    output_directory: Path | None = None,
) -> dict[str, Any]:
    """Evaluate saved classical models without retraining."""

    config = load_config()

    artifact_directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    evaluation_config = config["modeling"]["evaluation"]

    dpi = evaluation_config["figure_dpi"]

    paths = get_evaluation_paths(
        output_directory
    )

    classification, regression = (
        load_experiment_records()
    )

    protected_files = get_protected_files(
        classification,
        regression,
    )

    before_hashes = calculate_file_hashes(
        protected_files
    )

    protected_resolved = {
        path.resolve()
        for path in protected_files
    }

    if any(
        path.resolve() in protected_resolved
        for path in paths.values()
    ):
        raise ValueError(
            "Evaluation output overlaps a protected file"
        )

    initial_figures = set(
        plt.get_fignums()
    )

    try:

        dataset = load_model_dataset()

        transactions = load_interim_dataset(
            "customer_transactions"
        )

        dataset = attach_customer_country(
            dataset,
            transactions,
        )

        splits = split_dataset(dataset)

        verify_split_manifest(splits)

        # Only validation data is used for prediction.
        validation = splits["validation"]

        X_classification, y_classification = (
            get_model_inputs(validation)
        )

        X_regression, y_regression = (
            get_regression_inputs(validation)
        )

        verified_classification, probabilities = (
            verify_saved_classifiers(
                classification,
                X_classification,
                y_classification,
                artifact_directory,
            )
        )

        verified_regression, predictions = (
            verify_saved_regressors(
                regression,
                X_regression,
                y_regression,
                artifact_directory,
            )
        )

        ranked_classification = (
            rank_classification_models(
                classification
            )
        )

        ranked_regression = (
            rank_regression_models(
                regression
            )
        )

        metadata = build_selection_metadata(
            classification,
            regression,
        )

        selected_regressor = metadata[
            "selected_regressor"
        ]

        experiment_id = selected_regressor[
            "experiment_id"
        ]

        actual_clv = y_regression.to_numpy()

        predicted_clv = predictions[
            experiment_id
        ]

        regression_label = (
            selected_regressor["parameters"].get(
                "algorithm",
                selected_regressor["model_name"],
            )
        )

        # Verify original artifacts before publishing.
        verify_file_integrity(before_hashes)

        save_evaluation_csv(
            ranked_classification,
            paths["classification_csv"],
        )

        save_evaluation_csv(
            ranked_regression,
            paths["regression_csv"],
        )

        plot_jobs = [
            (
                "roc_comparison",
                plot_roc_comparison,
                (
                    y_classification.to_numpy(),
                    probabilities,
                ),
            ),
            (
                "confusion_matrices",
                plot_confusion_matrices,
                (ranked_classification,),
            ),
            (
                "classification_comparison",
                plot_classification_comparison,
                (ranked_classification,),
            ),
            (
                "regression_comparison",
                plot_regression_comparison,
                (ranked_regression,),
            ),
            (
                "actual_vs_predicted",
                plot_actual_vs_predicted,
                (
                    actual_clv,
                    predicted_clv,
                    regression_label,
                ),
            ),
            (
                "residual_analysis",
                plot_regression_residuals,
                (
                    actual_clv,
                    predicted_clv,
                    regression_label,
                ),
            ),
        ]

        for key, plot_function, arguments in plot_jobs:

            figure = plot_function(*arguments)

            try:

                save_evaluation_figure(
                    figure,
                    paths[key],
                    dpi=dpi,
                )

            finally:

                plt.close(figure)

        # Publish metadata after the comparison files.
        save_evaluation_json(
            metadata,
            paths["selection_json"],
        )

        for path in paths.values():

            if (
                not path.is_file()
                or path.stat().st_size == 0
            ):
                raise RuntimeError(
                    f"Evaluation artifact missing: {path}"
                )

        result = {
            "metadata": metadata,
            "classification": ranked_classification,
            "regression": ranked_regression,
            "verified_classification": verified_classification,
            "verified_regression": verified_regression,
            "paths": paths,
            "protected_files": len(protected_files),
        }

    finally:

        # Clean up only figures created by this run.
        new_figures = (
            set(plt.get_fignums())
            - initial_figures
        )

        for number in new_figures:

            plt.close(number)

        verify_file_integrity(
            before_hashes
        )

    logger.info(
        "Evaluation pipeline completed: %d artifacts",
        len(paths),
    )

    return result


def main() -> None:
    """Execute and summarize the evaluation pipeline."""

    configure_logging()

    # Command-line execution does not require a GUI.
    plt.switch_backend("Agg")

    result = run_evaluation()

    metadata = result["metadata"]

    print("\nCLASSICAL MODEL EVALUATION")

    print(
        "Selected classifier:",
        metadata["selected_classifier"]["model_name"],
    )

    print(
        "Selected regressor:",
        metadata["selected_regressor"]["parameters"].get(
            "algorithm",
            metadata["selected_regressor"]["model_name"],
        ),
    )

    print(
        "Validation customers:",
        metadata["validation_customers"],
    )

    print("\nGENERATED ARTIFACTS")

    for path in result["paths"].values():

        print(
            path.name,
            "|",
            path.stat().st_size,
            "bytes",
        )

    print(
        "\nProtected files:",
        result["protected_files"],
    )

    print(
        "Independent test evaluated:",
        metadata["independent_test_evaluated"],
    )

    print("\nEVALUATION PIPELINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()
