"""Tests for classical and ANN classifier comparison."""

import json

import numpy as np
import pandas as pd
import pytest

from src.models.ann_comparison import (
    CLASSICAL_MODELS,
    build_comparison_records,
    build_comparison_selection,
    validate_comparable_records,
    validate_comparison_destinations,
    METRIC_NAMES,
    validate_verified_classifiers,
)


@pytest.fixture
def classical_records() -> pd.DataFrame:
    """Create comparable classical experiment records."""

    scores = {
        "lightgbm": 0.81,
        "random_forest": 0.807,
        "logistic_regression": 0.804,
        "knn": 0.801,
        "xgboost": 0.798,
        "decision_tree": 0.788,
    }

    rows = []

    for index, name in enumerate(sorted(CLASSICAL_MODELS)):

        rows.append(
            {
                "experiment_id": f"classical_{index}",
                "timestamp": "2026-12-09T10:00:00+00:00",
                "model_name": name,
                "random_seed": 42,
                "training_customers": 100,
                "validation_customers": 20,
                "cv_folds": 5,
                "cv_roc_auc_mean": 0.79,
                "cv_roc_auc_std": 0.02,
                "accuracy": 0.8,
                "precision": 0.8,
                "recall": 0.8,
                "f1_score": 0.8,
                "roc_auc": scores[name],
                "true_negatives": 8,
                "false_positives": 2,
                "false_negatives": 2,
                "true_positives": 8,
                "threshold": 0.5,
                "cv_seconds": 2.0,
                "training_seconds": 1.0,
                "parameters": json.dumps({"random_state": 42}),
                "artifact_path": f"{name}.joblib",
            }
        )

    return pd.DataFrame(rows)


@pytest.fixture
def ann_records(
    classical_records: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compatible ANN experiment record."""

    record = classical_records.iloc[0].to_dict()

    record.update(
        {
            "experiment_id": "ann_experiment",
            "model_name": "ann",
            "roc_auc": 0.802,
            "artifact_path": "ann_churn.pt",
            "preprocessor_path": "ann_preprocessor.joblib",
            "input_dim": 60,
            "best_epoch": 1,
            "epochs_completed": 11,
            "stopped_early": True,
            "cv_recall_mean": 0.78,
            "cv_recall_std": 0.04,
            "cv_f1_mean": 0.76,
            "cv_f1_std": 0.02,
            "validation_loss": 0.53,
        }
    )

    return pd.DataFrame([record])


def test_valid_comparable_records(
    classical_records,
    ann_records,
):
    validate_comparable_records(
        classical_records,
        ann_records,
    )


def test_missing_classical_model(
    classical_records,
    ann_records,
):
    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records.iloc[:-1],
            ann_records,
        )


def test_unexpected_classical_model(
    classical_records,
    ann_records,
):
    classical_records.loc[0, "model_name"] = "unknown"

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


def test_duplicate_ann_record(
    classical_records,
    ann_records,
):
    duplicate = pd.concat(
        [ann_records, ann_records],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            duplicate,
        )


def test_invalid_ann_name(
    classical_records,
    ann_records,
):
    ann_records.loc[0, "model_name"] = "unknown"

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


def test_missing_common_column(
    classical_records,
    ann_records,
):
    ann_records = ann_records.drop(columns=["roc_auc"])

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


def test_duplicate_experiment_id(
    classical_records,
    ann_records,
):
    ann_records.loc[0, "experiment_id"] = (
        classical_records.iloc[0]["experiment_id"]
    )

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


@pytest.mark.parametrize(
    "column,value",
    [
        ("random_seed", 99),
        ("cv_folds", 3),
        ("threshold", 0.7),
        ("training_customers", 90),
        ("validation_customers", 30),
    ],
)
def test_incompatible_settings(
    classical_records,
    ann_records,
    column,
    value,
):
    ann_records.loc[0, column] = value

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_metric(
    classical_records,
    ann_records,
    value,
):
    ann_records.loc[0, "roc_auc"] = value

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


def test_different_class_distribution(
    classical_records,
    ann_records,
):
    ann_records.loc[0, "true_positives"] = 9

    with pytest.raises(ValueError):
        validate_comparable_records(
            classical_records,
            ann_records,
        )


def test_comparison_contains_seven_models(
    classical_records,
    ann_records,
):
    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    assert len(result) == 7

    assert set(result["model_name"]) == (
        CLASSICAL_MODELS | {"ann"}
    )


def test_comparison_rank_order(
    classical_records,
    ann_records,
):
    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    assert result["rank"].tolist() == list(range(1, 8))

    assert result["roc_auc"].is_monotonic_decreasing


def test_ann_model_family(
    classical_records,
    ann_records,
):
    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    ann = result.loc[
        result["model_name"] == "ann"
    ].iloc[0]

    assert ann["model_family"] == "deep_learning"


def test_ann_artifact_paths(
    classical_records,
    ann_records,
):
    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    ann = result.loc[
        result["model_name"] == "ann"
    ].iloc[0]

    assert ann["artifact_path"] == "ann/ann_churn.pt"

    assert ann["preprocessor_path"] == (
        "ann/ann_preprocessor.joblib"
    )


def test_classical_preprocessor_embedded(
    classical_records,
    ann_records,
):
    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    classical = result.loc[
        result["model_family"] == "classical_ml"
    ]

    assert (
        classical["preprocessor_path"]
        == "embedded_in_pipeline"
    ).all()


def test_comparison_does_not_mutate_inputs(
    classical_records,
    ann_records,
):
    original_classical = classical_records.copy(deep=True)

    original_ann = ann_records.copy(deep=True)

    build_comparison_records(
        classical_records,
        ann_records,
    )

    pd.testing.assert_frame_equal(
        classical_records,
        original_classical,
    )

    pd.testing.assert_frame_equal(
        ann_records,
        original_ann,
    )


def test_cross_validation_target_flag(
    classical_records,
    ann_records,
):
    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    assert not result["cv_auc_target_met"].any()


def test_single_class_model_not_eligible(
    classical_records,
    ann_records,
):
    ann_records.loc[0, "roc_auc"] = 0.99

    ann_records.loc[0, "recall"] = 1.0

    ann_records.loc[0, "true_positives"] = 10
    ann_records.loc[0, "false_negatives"] = 0
    ann_records.loc[0, "true_negatives"] = 0
    ann_records.loc[0, "false_positives"] = 10

    result = build_comparison_records(
        classical_records,
        ann_records,
    )

    ann = result.loc[
        result["model_name"] == "ann"
    ].iloc[0]

    assert bool(ann["single_class_prediction"])

    assert not bool(ann["eligible_for_selection"])


def test_select_lightgbm(
    classical_records,
    ann_records,
):
    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    result = build_comparison_selection(comparison)

    assert (
        result["selected_classifier"]["model_name"]
        == "lightgbm"
    )


def test_select_ann_when_best(
    classical_records,
    ann_records,
):
    ann_records.loc[0, "roc_auc"] = 0.85

    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    result = build_comparison_selection(comparison)

    selected = result["selected_classifier"]

    assert selected["model_name"] == "ann"

    assert selected["model_family"] == "deep_learning"


def test_no_eligible_classifier(
    classical_records,
    ann_records,
):
    classical_records["roc_auc"] = 0.7

    ann_records["roc_auc"] = 0.7

    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    with pytest.raises(ValueError):
        build_comparison_selection(comparison)


def test_incomplete_comparison(
    classical_records,
    ann_records,
):
    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    with pytest.raises(ValueError):
        build_comparison_selection(
            comparison.iloc[:-1]
        )


def test_provisional_selection(
    classical_records,
    ann_records,
):
    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    result = build_comparison_selection(comparison)

    assert result["selection_status"] == "provisional"

    assert result["evaluation_partition"] == "validation"

    assert result["independent_test_evaluated"] is False


def test_ann_comparison_difference(
    classical_records,
    ann_records,
):
    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    result = build_comparison_selection(comparison)

    assert result["ann_comparison"][
        "classical_minus_ann_roc_auc"
    ] == pytest.approx(0.008)


def test_selection_json_serializable(
    classical_records,
    ann_records,
):
    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    result = build_comparison_selection(comparison)

    serialized = json.dumps(
        result,
        allow_nan=False,
    )

    assert json.loads(serialized) == result


def test_valid_output_destinations(tmp_path):
    paths = {
        "model_comparison": tmp_path / "comparison.csv",
        "selection_metadata": tmp_path / "selection.json",
    }

    validate_comparison_destinations(paths)


@pytest.mark.parametrize(
    "name",
    ["model_comparison", "selection_metadata"],
)
def test_existing_output_rejected(tmp_path, name):
    paths = {
        "model_comparison": tmp_path / "comparison.csv",
        "selection_metadata": tmp_path / "selection.json",
    }

    paths[name].write_text(
        "existing artifact",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        validate_comparison_destinations(paths)

    assert paths[name].read_text(
        encoding="utf-8"
    ) == "existing artifact"


def test_duplicate_output_destinations(tmp_path):
    path = tmp_path / "duplicate"

    paths = {
        "model_comparison": path,
        "selection_metadata": path,
    }

    with pytest.raises(ValueError):
        validate_comparison_destinations(paths)

@pytest.fixture
def verified_records(
    classical_records: pd.DataFrame,
) -> pd.DataFrame:
    """Reproduce the actual prediction verification schema."""

    columns = [
        "experiment_id",
        "model_name",
        "artifact_path",
        "validation_customers",
        *METRIC_NAMES,
    ]

    verified = classical_records.loc[
        :, columns
    ].copy()

    verified["verified"] = True

    return verified


def test_verified_classifier_schema(
    classical_records,
    verified_records,
) -> None:
    """Accept the intentionally reduced verification schema."""

    assert len(verified_records.columns) < len(
        classical_records.columns
    )

    assert "timestamp" not in verified_records.columns

    assert "parameters" not in verified_records.columns

    validate_verified_classifiers(
        classical_records,
        verified_records,
    )


def test_verified_classifier_count_mismatch(
    classical_records,
    verified_records,
) -> None:

    with pytest.raises(
        ValueError,
        match="count mismatch",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records.iloc[:-1],
        )


@pytest.mark.parametrize(
    "column",
    [
        "experiment_id",
        "model_name",
        "artifact_path",
        "validation_customers",
        "verified",
        "roc_auc",
        "recall",
    ],
)
def test_missing_verification_column(
    classical_records,
    verified_records,
    column,
) -> None:

    incomplete = verified_records.drop(
        columns=[column]
    )

    with pytest.raises(
        ValueError,
        match="Missing verified classifier columns",
    ):

        validate_verified_classifiers(
            classical_records,
            incomplete,
        )


def test_duplicate_verified_experiment(
    classical_records,
    verified_records,
) -> None:

    verified_records.loc[1, "experiment_id"] = (
        verified_records.loc[0, "experiment_id"]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate verified experiment",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_duplicate_verified_model(
    classical_records,
    verified_records,
) -> None:

    verified_records.loc[1, "model_name"] = (
        verified_records.loc[0, "model_name"]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate verified classifier",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_unknown_verified_experiment(
    classical_records,
    verified_records,
) -> None:

    verified_records.loc[0, "experiment_id"] = (
        "unknown_experiment"
    )

    with pytest.raises(
        ValueError,
        match="identifiers do not match",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_unknown_verified_model(
    classical_records,
    verified_records,
) -> None:

    verified_records.loc[0, "model_name"] = "unknown"

    with pytest.raises(
        ValueError,
        match="names do not match",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


@pytest.mark.parametrize(
    "status",
    [False, "True", 1, None],
)
def test_invalid_verification_status(
    classical_records,
    verified_records,
    status,
) -> None:

    verified_records["verified"] = (
        verified_records["verified"].astype(object)
    )

    verified_records.loc[0, "verified"] = status

    with pytest.raises(
        ValueError,
        match="Classifier verification failed",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_verified_artifact_mismatch(
    classical_records,
    verified_records,
) -> None:

    verified_records.loc[0, "artifact_path"] = (
        "incorrect.joblib"
    )

    with pytest.raises(
        ValueError,
        match="identity mismatch",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_verified_customer_count_mismatch(
    classical_records,
    verified_records,
) -> None:

    verified_records.loc[0, "validation_customers"] = 99

    with pytest.raises(
        ValueError,
        match="identity mismatch",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_verified_model_identity_mismatch(
    classical_records,
    verified_records,
) -> None:

    first = verified_records.loc[0, "model_name"]

    second = verified_records.loc[1, "model_name"]

    verified_records.loc[0, "model_name"] = second

    verified_records.loc[1, "model_name"] = first

    with pytest.raises(
        ValueError,
        match="identity mismatch",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


@pytest.mark.parametrize(
    "metric",
    METRIC_NAMES,
)
def test_verified_metric_mismatch(
    classical_records,
    verified_records,
    metric,
) -> None:

    verified_records.loc[0, metric] += 1

    with pytest.raises(
        ValueError,
        match="Metric reproduction mismatch",
    ):

        validate_verified_classifiers(
            classical_records,
            verified_records,
        )


def test_verified_records_order_independent(
    classical_records,
    verified_records,
) -> None:

    shuffled = verified_records.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    validate_verified_classifiers(
        classical_records,
        shuffled,
    )


def test_verification_preserves_original_records(
    classical_records,
    verified_records,
) -> None:

    original = classical_records.copy(deep=True)

    reproduced = verified_records.copy(deep=True)

    validate_verified_classifiers(
        classical_records,
        verified_records,
    )

    pd.testing.assert_frame_equal(
        classical_records,
        original,
    )

    pd.testing.assert_frame_equal(
        verified_records,
        reproduced,
    )


def test_comparison_with_reduced_verified_schema(
    classical_records,
    verified_records,
    ann_records,
) -> None:
    """Regression test for the original comparison KeyError."""

    validate_verified_classifiers(
        classical_records,
        verified_records,
    )

    comparison = build_comparison_records(
        classical_records,
        ann_records,
    )

    assert len(comparison) == 7

    assert "timestamp" in comparison.columns

    assert "parameters" in comparison.columns

    assert "cv_roc_auc_mean" in comparison.columns

    assert "training_customers" in comparison.columns

    assert comparison["rank"].tolist() == list(
        range(1, 8)
    )

    selection = build_comparison_selection(
        comparison
    )

    assert (
        selection["selected_classifier"]["model_name"]
        == "lightgbm"
    )


def test_pipeline_reduced_verification_schema(
    classical_records,
    verified_records,
    ann_records,
    tmp_path,
    monkeypatch,
) -> None:
    """Exercise the complete pipeline with reduced-schema results."""

    from src.models import ann_comparison

    protected = tmp_path / "protected.csv"

    protected.write_bytes(b"original-data")

    paths = {
        "model_comparison": tmp_path / "comparison.csv",
        "selection_metadata": tmp_path / "selection.json",
    }

    train = pd.DataFrame(
        {"customer_id": range(100)}
    )

    validation = pd.DataFrame(
        {"customer_id": range(20)}
    )

    X = pd.DataFrame(
        {"feature": np.arange(20)}
    )

    y = pd.Series([0, 1] * 10)

    probabilities = {
        name: np.full(20, 0.5)
        for name in CLASSICAL_MODELS
    }

    metadata = {
        "experiment_id": ann_records.iloc[0][
            "experiment_id"
        ]
    }

    monkeypatch.setattr(
        ann_comparison,
        "get_ann_paths",
        lambda: paths,
    )

    monkeypatch.setattr(
        ann_comparison,
        "load_experiment_records",
        lambda: (
            classical_records,
            pd.DataFrame(),
        ),
    )

    monkeypatch.setattr(
        ann_comparison,
        "get_comparison_protected_files",
        lambda *args: [protected],
    )

    monkeypatch.setattr(
        ann_comparison,
        "load_ann_records",
        lambda paths: (
            ann_records,
            metadata,
        ),
    )

    monkeypatch.setattr(
        ann_comparison,
        "load_ann_training_frames",
        lambda: (
            train,
            validation,
        ),
    )

    monkeypatch.setattr(
        ann_comparison,
        "get_model_inputs",
        lambda frame: (X, y),
    )

    monkeypatch.setattr(
        ann_comparison,
        "verify_saved_classifiers",
        lambda *args: (
            verified_records,
            probabilities.copy(),
        ),
    )

    monkeypatch.setattr(
        ann_comparison,
        "reproduce_ann_predictions",
        lambda *args: np.full(20, 0.5),
    )

    result = ann_comparison.run_ann_comparison()

    assert result["verified_classifiers"] == 7

    assert result["protected_files"] == 1

    assert len(result["comparison"]) == 7

    assert paths["model_comparison"].is_file()

    assert paths["selection_metadata"].is_file()

    assert protected.read_bytes() == b"original-data"

    restored = pd.read_csv(
        paths["model_comparison"]
    )

    assert "timestamp" in restored.columns

    assert "parameters" in restored.columns

    assert len(restored) == 7

    selection = json.loads(
        paths["selection_metadata"].read_text(
            encoding="utf-8"
        )
    )

    assert (
        selection["selected_classifier"]["model_name"]
        == "lightgbm"
    )

    assert selection[
        "independent_test_evaluated"
    ] is False