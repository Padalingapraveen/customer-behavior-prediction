"""Compare verified classical classifiers with the trained ANN."""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.ann_batching import build_validation_loader
from src.models.ann_dataset import (
    create_ann_partition,
    load_ann_training_frames,
)
from src.models.ann_experiment_logger import (
    validate_ann_experiment,
)
from src.models.ann_metadata import build_ann_experiment_record
from src.models.ann_persistence import (
    get_ann_paths,
    load_ann_model,
    load_ann_preprocessor,
)
from src.models.ann_training import (
    build_loss_function,
    evaluate_ann,
)
from src.models.evaluation import (
    load_experiment_records,
    rank_classification_models,
)
from src.models.evaluation_persistence import (
    save_evaluation_csv,
    save_evaluation_json,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.models.model_selection import (
    select_classification_candidate,
)
from src.models.prediction_verification import (
    verify_metric_consistency,
    verify_saved_classifiers,
)
from src.models.preprocessing import get_model_inputs
from src.utils.config import get_project_path, load_config

logger = logging.getLogger(__name__)


CLASSICAL_MODELS = {
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "knn",
}

METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
    "threshold",
)

ANN_REQUIRED_ARTIFACTS = (
    "model",
    "preprocessor",
    "metadata",
    "experiment_log",
    "training_history",
    "learning_curves",
)


def load_ann_records(
    paths: dict[str, Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and verify the official ANN experiment."""

    for name in ANN_REQUIRED_ARTIFACTS:
        path = paths[name]

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty ANN artifact: {path}")

    metadata = json.loads(
        paths["metadata"].read_text(encoding="utf-8")
    )

    records = pd.read_csv(
        paths["experiment_log"],
        float_precision="round_trip",
    )

    if len(records) != 1:
        raise ValueError(
            "Exactly one official ANN experiment is required"
        )

    record = records.iloc[0].to_dict()

    validate_ann_experiment(record)

    if metadata["model_name"] != "ann":
        raise ValueError("Invalid ANN model name")

    if metadata["framework"] != "pytorch":
        raise ValueError("Invalid ANN framework")

    if metadata["evaluation_partition"] != "validation":
        raise ValueError("Invalid ANN evaluation partition")

    if metadata["independent_test_evaluated"] is not False:
        raise ValueError(
            "Independent test partition must remain unused"
        )

    if metadata["selection_status"] != "provisional":
        raise ValueError("Invalid ANN selection status")

    expected = build_ann_experiment_record(metadata)

    if set(record) != set(expected):
        raise ValueError("ANN experiment schema mismatch")

    for name, value in expected.items():

        actual = record[name]

        if name == "parameters":
            matches = json.loads(actual) == json.loads(value)

        elif isinstance(value, bool):
            matches = (
                isinstance(actual, (bool, np.bool_))
                and actual == value
            )

        elif isinstance(value, (int, float)):
            matches = np.isclose(
                actual,
                value,
                rtol=1e-7,
                atol=1e-8,
            )

        else:
            matches = actual == value

        if not matches:
            raise ValueError(
                f"ANN metadata mismatch: {name}"
            )

    for name in ANN_REQUIRED_ARTIFACTS:

        if metadata["artifacts"][name] != paths[name].name:
            raise ValueError(
                f"ANN artifact name mismatch: {name}"
            )

    return records, metadata


def validate_comparable_records(
    classical: pd.DataFrame,
    ann: pd.DataFrame,
) -> None:
    """Ensure classifiers use comparable evaluation settings."""

    if len(classical) != 6:
        raise ValueError(
            "Exactly six classical classifiers are required"
        )

    if set(classical["model_name"]) != CLASSICAL_MODELS:
        raise ValueError("Unexpected classical model names")

    if len(ann) != 1 or ann.iloc[0]["model_name"] != "ann":
        raise ValueError("Exactly one ANN record is required")

    missing = set(classical.columns) - set(ann.columns)

    if missing:
        raise ValueError(
            f"Missing ANN comparison columns: {sorted(missing)}"
        )

    combined = pd.concat(
        [
            classical,
            ann.loc[:, classical.columns],
        ],
        ignore_index=True,
    )

    if combined["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment identifiers")

    config = load_config()

    expected_settings = {
        "random_seed": config["project"]["random_seed"],
        "cv_folds": config["modeling"][
            "cross_validation"
        ]["n_splits"],
        "threshold": config["modeling"][
            "classification"
        ]["probability_threshold"],
    }

    for name, expected in expected_settings.items():

        values = combined[name].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid values: {name}")

        if not np.allclose(
            values,
            expected,
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(
                f"Inconsistent comparison setting: {name}"
            )

    for name in (
        "training_customers",
        "validation_customers",
    ):
        values = combined[name].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values <= 0).any()
            or (values != np.floor(values)).any()
            or len(np.unique(values)) != 1
        ):
            raise ValueError(
                f"Inconsistent customer counts: {name}"
            )

    for name in METRIC_NAMES + (
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
    ):
        values = combined[name].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite metric: {name}")

    actual_positive = (
        combined["true_positives"]
        + combined["false_negatives"]
    )

    actual_negative = (
        combined["true_negatives"]
        + combined["false_positives"]
    )

    if (
        actual_positive.nunique() != 1
        or actual_negative.nunique() != 1
        or (actual_positive <= 0).any()
        or (actual_negative <= 0).any()
    ):
        raise ValueError(
            "Validation class distributions do not match"
        )

    if not (
        actual_positive + actual_negative
        == combined["validation_customers"]
    ).all():
        raise ValueError("Invalid confusion matrix totals")


def reproduce_ann_predictions(
    validation: pd.DataFrame,
    record: pd.Series,
    paths: dict[str, Path],
) -> np.ndarray:
    """Reproduce validation predictions from saved ANN artifacts."""

    if len(validation) != int(record["validation_customers"]):
        raise ValueError(
            "ANN validation customer count mismatch"
        )

    input_dim = int(record["input_dim"])

    model = load_ann_model(
        paths["model"],
        input_dim,
    )

    preprocessor = load_ann_preprocessor(
        paths["preprocessor"]
    )

    X, y = get_model_inputs(validation)

    transformed = preprocessor.transform(X)

    partition = create_ann_partition(
        transformed,
        y,
        validation["customer_id"],
    )

    if partition.input_dim != input_dim:
        raise ValueError("ANN input dimension mismatch")

    loader = build_validation_loader(partition)

    result = evaluate_ann(
        model=model,
        loader=loader,
        criterion=build_loss_function(),
        device=torch.device("cpu"),
        threshold=float(record["threshold"]),
    )

    np.testing.assert_array_equal(
        result.labels,
        y.to_numpy(),
    )

    verify_metric_consistency(
        record,
        result.metrics,
        METRIC_NAMES,
    )

    if not np.isclose(
        result.loss,
        float(record["validation_loss"]),
        rtol=1e-7,
        atol=1e-8,
    ):
        raise ValueError(
            "Restored ANN validation loss mismatch"
        )

    logger.info(
        "ANN validation predictions reproduced: %s customers",
        len(result.probabilities),
    )

    return result.probabilities


def build_comparison_records(
    classical: pd.DataFrame,
    ann: pd.DataFrame,
) -> pd.DataFrame:
    """Combine and rank the seven verified classifiers."""

    validate_comparable_records(classical, ann)

    combined = pd.concat(
        [
            classical,
            ann.loc[:, classical.columns],
        ],
        ignore_index=True,
    )

    combined["model_family"] = np.where(
        combined["model_name"] == "ann",
        "deep_learning",
        "classical_ml",
    )

    combined["artifact_path"] = [
        f"ann/{name}" if model == "ann" else name
        for model, name in zip(
            combined["model_name"],
            combined["artifact_path"],
        )
    ]

    combined["preprocessor_path"] = [
        (
            f"ann/{ann.iloc[0]['preprocessor_path']}"
            if name == "ann"
            else "embedded_in_pipeline"
        )
        for name in combined["model_name"]
    ]

    ranked = rank_classification_models(combined)

    target = load_config()["modeling"][
        "performance_targets"
    ]["churn_roc_auc"]

    ranked["cv_auc_target_met"] = (
        ranked["cv_roc_auc_mean"] >= target
    )

    ranked["eligible_for_selection"] = (
        ranked["all_targets_met"]
        & ~ranked["single_class_prediction"]
    )

    return ranked


def build_comparison_selection(
    comparison: pd.DataFrame,
) -> dict[str, Any]:
    """Select the strongest eligible churn classifier."""

    if len(comparison) != 7:
        raise ValueError(
            "Seven comparison records are required"
        )

    if comparison["model_name"].duplicated().any():
        raise ValueError("Duplicate model names")

    eligible = comparison[
        comparison["eligible_for_selection"]
    ]

    if eligible.empty:
        raise ValueError(
            "No classifier satisfies the selection criteria"
        )

    # The existing selection function performs its own ranking.
    # Remove the previously generated rank to avoid duplication.
    unranked = comparison.drop(columns=["rank"])

    selected = select_classification_candidate(
        unranked
    )

    selected_row = comparison.loc[
        comparison["model_name"] == selected["model_name"]
    ].iloc[0]

    selected["model_family"] = str(
        selected_row["model_family"]
    )

    selected["preprocessor_path"] = str(
        selected_row["preprocessor_path"]
    )

    selected["cross_validation"]["roc_auc_target_met"] = bool(
        selected_row["cv_auc_target_met"]
    )

    selected["selection_reason"] = (
        "Highest validation ROC-AUC among eligible "
        "classical and deep learning classifiers, "
        "with both validation targets satisfied "
        "and both predicted classes represented."
    )

    ann = comparison.loc[
        comparison["model_name"] == "ann"
    ].iloc[0]

    classical = comparison.loc[
        comparison["model_family"] == "classical_ml"
    ].sort_values("rank").iloc[0]

    config = load_config()

    limitations = [
        "Independent test evaluation has not been performed.",
        "Validation data was used for model selection.",
        "Random customer splits do not establish temporal generalization.",
        "Classical tuning and ANN checkpoint selection use different training procedures.",
        "Cross-validation estimates are not independent test results.",
    ]

    if not bool(selected_row["cv_auc_target_met"]):
        limitations.append(
            "Selected classifier mean cross-validation "
            "ROC-AUC is below the configured target."
        )

    if not bool(ann["cv_auc_target_met"]):
        limitations.append(
            "ANN mean cross-validation ROC-AUC "
            "is below the configured target."
        )

    return {
        "schema_version": "1.0",
        "evaluation_stage": "classical_vs_ann",
        "evaluation_partition": "validation",
        "selection_status": "provisional",
        "independent_test_evaluated": False,
        "random_seed": int(selected_row["random_seed"]),
        "training_customers": int(
            selected_row["training_customers"]
        ),
        "validation_customers": int(
            selected_row["validation_customers"]
        ),
        "performance_targets": {
            "roc_auc": float(
                config["modeling"]["performance_targets"][
                    "churn_roc_auc"
                ]
            ),
            "recall": float(
                config["modeling"]["performance_targets"][
                    "churn_recall"
                ]
            ),
        },
        "experiment_summary": {
            "total_classifiers": len(comparison),
            "classical_classifiers": 6,
            "deep_learning_classifiers": 1,
            "eligible_classifiers": len(eligible),
        },
        "selected_classifier": selected,
        "ann_comparison": {
            "rank": int(ann["rank"]),
            "validation_roc_auc": float(ann["roc_auc"]),
            "validation_recall": float(ann["recall"]),
            "validation_f1_score": float(ann["f1_score"]),
            "cv_roc_auc_mean": float(
                ann["cv_roc_auc_mean"]
            ),
            "validation_targets_met": bool(
                ann["all_targets_met"]
            ),
            "cv_roc_auc_target_met": bool(
                ann["cv_auc_target_met"]
            ),
            "best_classical_model": str(
                classical["model_name"]
            ),
            "best_classical_roc_auc": float(
                classical["roc_auc"]
            ),
            "classical_minus_ann_roc_auc": float(
                classical["roc_auc"] - ann["roc_auc"]
            ),
        },
        "limitations": limitations,
    }


def get_comparison_protected_files(
    classical: pd.DataFrame,
    regression: pd.DataFrame,
    paths: dict[str, Path],
) -> list[Path]:
    """Identify historical artifacts that must remain unchanged."""

    config = load_config()

    artifacts = get_project_path(
        config["paths"]["model_artifacts"]
    )

    processed = get_project_path(
        config["paths"]["processed_data"]
    )

    output = config["modeling"]["output"]

    protected = [
        processed / output["split_manifest"],
        artifacts / output["experiment_log"],
        artifacts / output["regression_experiment_log"],
    ]

    protected.extend(
        artifacts / name
        for name in classical["artifact_path"]
    )

    protected.extend(
        artifacts / name
        for name in regression["artifact_path"]
    )

    protected.extend(
        paths[name]
        for name in ANN_REQUIRED_ARTIFACTS
    )

    return list(dict.fromkeys(protected))


def validate_comparison_destinations(
    paths: dict[str, Path],
) -> None:
    """Prevent overwriting existing comparison artifacts."""

    for name in (
        "model_comparison",
        "selection_metadata",
    ):
        path = paths[name]

        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"Comparison artifact already exists: {path}"
            )

    if (
        paths["model_comparison"].resolve()
        == paths["selection_metadata"].resolve()
    ):
        raise ValueError(
            "Comparison destinations must be different"
        )

def validate_verified_classifiers(
    classical: pd.DataFrame,
    verified: pd.DataFrame,
) -> None:
    """Confirm reproduced results match original experiment records."""

    required_columns = {
        "experiment_id",
        "model_name",
        "artifact_path",
        "validation_customers",
        "verified",
        *METRIC_NAMES,
    }

    missing = required_columns - set(verified.columns)

    if missing:
        raise ValueError(
            f"Missing verified classifier columns: {sorted(missing)}"
        )

    if len(verified) != len(classical):
        raise ValueError(
            "Verified classifier count mismatch"
        )

    if verified["experiment_id"].duplicated().any():
        raise ValueError(
            "Duplicate verified experiment identifiers"
        )

    if verified["model_name"].duplicated().any():
        raise ValueError(
            "Duplicate verified classifier names"
        )

    if set(verified["experiment_id"]) != set(
        classical["experiment_id"]
    ):
        raise ValueError(
            "Verified experiment identifiers do not match"
        )

    if set(verified["model_name"]) != set(
        classical["model_name"]
    ):
        raise ValueError(
            "Verified classifier names do not match"
        )

    verified_lookup = verified.set_index(
        "experiment_id"
    )

    for _, original in classical.iterrows():

        experiment_id = original["experiment_id"]

        reproduced = verified_lookup.loc[
            experiment_id
        ]

        status = reproduced["verified"]

        if (
            not isinstance(status, (bool, np.bool_))
            or not bool(status)
        ):
            raise ValueError(
                f"Classifier verification failed: {experiment_id}"
            )

        for name in (
            "model_name",
            "artifact_path",
            "validation_customers",
        ):

            if reproduced[name] != original[name]:
                raise ValueError(
                    f"Verified classifier identity mismatch: "
                    f"{experiment_id}, {name}"
                )

        verify_metric_consistency(
            original,
            reproduced.to_dict(),
            METRIC_NAMES,
        )

    logger.info(
        "Verified classifier records matched: %d experiments",
        len(verified),
    )
def run_ann_comparison() -> dict[str, Any]:
    """Verify saved models and publish the final comparison."""

    paths = get_ann_paths()

    validate_comparison_destinations(paths)

    classical, regression = load_experiment_records()

    protected = get_comparison_protected_files(
        classical,
        regression,
        paths,
    )

    hashes = calculate_file_hashes(protected)

    created: list[Path] = []

    try:

        ann, metadata = load_ann_records(paths)

        validate_comparable_records(classical, ann)

        train, validation = load_ann_training_frames()

        record = ann.iloc[0]

        if len(train) != int(record["training_customers"]):
            raise ValueError(
                "Training customer count mismatch"
            )

        if len(validation) != int(
            record["validation_customers"]
        ):
            raise ValueError(
                "Validation customer count mismatch"
            )

        X, y = get_model_inputs(validation)

        config = load_config()

        artifact_directory = get_project_path(
            config["paths"]["model_artifacts"]
        )

        verified, probabilities = verify_saved_classifiers(
            classical,
            X,
            y,
            artifact_directory,
        )

        if set(probabilities) != CLASSICAL_MODELS:
            raise ValueError(
                "Incomplete classical prediction verification"
            )

        # Confirm that every reproduced experiment matches
        # its original complete experiment record.
        validate_verified_classifiers(
            classical,
            verified,
        )

        ann_probabilities = reproduce_ann_predictions(
            validation,
            record,
            paths,
        )

        probabilities["ann"] = ann_probabilities

        for name, values in probabilities.items():

            values = np.asarray(values)

            if (
                values.shape != (len(validation),)
                or not np.isfinite(values).all()
                or (values < 0).any()
                or (values > 1).any()
            ):
                raise ValueError(
                    f"Invalid reproduced predictions: {name}"
                )

        # Use the complete original experiment records.
        # The verified DataFrame contains only reproduced
        # metrics and identity information.
        comparison = build_comparison_records(
            classical,
            ann,
        )

        selection = build_comparison_selection(
            comparison
        )

        if metadata["experiment_id"] != str(
            record["experiment_id"]
        ):
            raise ValueError(
                "ANN experiment identifier mismatch"
            )

        verify_file_integrity(hashes)

        validate_comparison_destinations(paths)

        save_evaluation_csv(
            comparison,
            paths["model_comparison"],
        )

        created.append(paths["model_comparison"])

        save_evaluation_json(
            selection,
            paths["selection_metadata"],
        )

        created.append(paths["selection_metadata"])

        verify_file_integrity(hashes)

        logger.info(
            "Verified seven classifiers. Selected model: %s",
            selection["selected_classifier"]["model_name"],
        )

        return {
            "comparison": comparison,
            "selection": selection,
            "paths": paths,
            "verified_classifiers": len(probabilities),
            "protected_files": len(protected),
        }

    except Exception:

        for path in reversed(created):
            path.unlink(missing_ok=True)

        raise

    finally:

        verify_file_integrity(hashes)

def main() -> None:
    """Execute the verified model comparison."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    result = run_ann_comparison()

    comparison = result["comparison"]

    selection = result["selection"]

    columns = [
        "rank",
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "cv_roc_auc_mean",
        "all_targets_met",
        "eligible_for_selection",
    ]

    print("=" * 75)
    print("CLASSICAL ML VS ANN COMPARISON")
    print("=" * 75)

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nPROVISIONAL MODEL SELECTION")

    print(
        json.dumps(
            selection["selected_classifier"],
            indent=4,
        )
    )

    print("\nANN COMPARISON")

    print(
        json.dumps(
            selection["ann_comparison"],
            indent=4,
        )
    )

    print("\nDOCUMENTED LIMITATIONS")

    for limitation in selection["limitations"]:
        print(f"- {limitation}")

    print("\nGENERATED ARTIFACTS")

    for name in (
        "model_comparison",
        "selection_metadata",
    ):
        path = result["paths"][name]

        print(
            f"{path} | {path.stat().st_size} bytes"
        )

    print("\nVERIFICATION SUMMARY")

    print(
        "Verified classifiers:",
        result["verified_classifiers"],
    )

    print(
        "Protected historical files:",
        result["protected_files"],
    )

    print("Historical file integrity: PASS")
    print("Independent test evaluated: False")
    print("Selection status: provisional")

    print("\nSTEP 304 MODEL COMPARISON COMPLETED")


if __name__ == "__main__":
    main()