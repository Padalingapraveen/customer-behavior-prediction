
"""Tests for saved model prediction reproduction."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
)

from src.models.metrics import evaluate_classification
from src.models.prediction_verification import (
    CLASSIFICATION_METRICS,
    load_saved_model,
    reproduce_classification,
    reproduce_regression,
    validate_prediction_inputs,
    verify_metric_consistency,
    verify_saved_classifiers,
    verify_saved_regressors,
)
from src.models.regression_metrics import evaluate_regression


@pytest.fixture
def classification_case() -> tuple[
    Any,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Create a fitted classifier and experiment record."""

    X = pd.DataFrame({
        "feature": np.arange(10, dtype=float)
    })

    y = pd.Series(
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    )

    model = LogisticRegression(
        random_state=42
    ).fit(X, y)

    probabilities = model.predict_proba(X)[:, 1]

    metrics = evaluate_classification(
        y.to_numpy(),
        probabilities,
        0.5,
    )

    record = pd.Series({
        "experiment_id": "classification_1",
        "model_name": "logistic_regression",
        "artifact_path": "classifier.joblib",
        "validation_customers": len(X),
        "threshold": 0.5,
        **metrics,
    })

    return model, X, y, record


@pytest.fixture
def regression_case() -> tuple[
    Any,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Create a fitted regressor and experiment record."""

    X = pd.DataFrame({
        "feature": np.arange(10, dtype=float)
    })

    y = pd.Series(
        np.arange(10, dtype=float) * 20 + 10
    )

    model = LinearRegression().fit(X, y)

    metrics = evaluate_regression(
        y.to_numpy(),
        model.predict(X),
    )

    record = pd.Series({
        "experiment_id": "regression_1",
        "model_name": "clv_regression",
        "artifact_path": "regressor.joblib",
        "validation_customers": len(X),
        **metrics,
    })

    return model, X, y, record


def test_load_saved_model(
    classification_case: tuple,
    tmp_path: Path,
) -> None:
    """Load a valid fitted model artifact."""

    model, X, _, _ = classification_case

    joblib.dump(
        model,
        tmp_path / "classifier.joblib",
    )

    loaded = load_saved_model(
        tmp_path,
        "classifier.joblib",
    )

    np.testing.assert_allclose(
        loaded.predict_proba(X),
        model.predict_proba(X),
    )


def test_missing_artifact(
    tmp_path: Path,
) -> None:
    """Reject missing model files."""

    with pytest.raises(
        FileNotFoundError,
        match="Model artifact not found",
    ):
        load_saved_model(
            tmp_path,
            "missing.joblib",
        )


@pytest.mark.parametrize(
    "filename",
    [
        "../outside.joblib",
        "model.pkl",
        "nested/model.joblib",
    ],
)
def test_invalid_artifact_path(
    tmp_path: Path,
    filename: str,
) -> None:
    """Reject invalid artifact references."""

    with pytest.raises(
        ValueError,
        match="Invalid model artifact path",
    ):
        load_saved_model(
            tmp_path,
            filename,
        )


def test_invalid_model_artifact(
    tmp_path: Path,
) -> None:
    """Reject objects without prediction support."""

    joblib.dump(
        {"invalid": True},
        tmp_path / "invalid.joblib",
    )

    with pytest.raises(
        TypeError,
        match="does not support prediction",
    ):
        load_saved_model(
            tmp_path,
            "invalid.joblib",
        )


def test_classification_reproduction(
    classification_case: tuple,
) -> None:
    """Reproduce all recorded classifier metrics."""

    model, X, y, record = classification_case

    metrics, probabilities = reproduce_classification(
        model,
        X,
        y,
        record,
    )

    assert probabilities.shape == (10,)

    for metric in CLASSIFICATION_METRICS:
        assert metrics[metric] == pytest.approx(
            record[metric]
        )


def test_regression_reproduction(
    regression_case: tuple,
) -> None:
    """Reproduce recorded regression metrics."""

    model, X, y, record = regression_case

    metrics, predictions = reproduce_regression(
        model,
        X,
        y,
        record,
    )

    np.testing.assert_allclose(
        predictions,
        model.predict(X),
    )

    assert metrics["r2"] == pytest.approx(
        record["r2"]
    )


def test_metric_mismatch(
    classification_case: tuple,
) -> None:
    """Reject a classifier with inconsistent recorded metrics."""

    model, X, y, record = classification_case

    record["roc_auc"] = 0.1

    with pytest.raises(
        ValueError,
        match="Metric reproduction mismatch",
    ):
        reproduce_classification(
            model,
            X,
            y,
            record,
        )


def test_regression_metric_mismatch(
    regression_case: tuple,
) -> None:
    """Reject inconsistent regression metrics."""

    model, X, y, record = regression_case

    record["r2"] = 0.1

    with pytest.raises(
        ValueError,
        match="Metric reproduction mismatch",
    ):
        reproduce_regression(
            model,
            X,
            y,
            record,
        )


def test_missing_metric() -> None:
    """Reject missing verification metrics."""

    with pytest.raises(
        ValueError,
        match="Missing verification metric",
    ):
        verify_metric_consistency(
            pd.Series({"accuracy": 0.8}),
            {},
            ("accuracy",),
        )


def test_nonfinite_metric() -> None:
    """Reject non-finite verification metrics."""

    with pytest.raises(
        ValueError,
        match="Non-finite verification metric",
    ):
        verify_metric_consistency(
            pd.Series({"accuracy": 0.8}),
            {"accuracy": np.nan},
            ("accuracy",),
        )


def test_empty_inputs(
    classification_case: tuple,
) -> None:
    """Reject empty validation datasets."""

    _, X, y, _ = classification_case

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        validate_prediction_inputs(
            X.iloc[:0],
            y.iloc[:0],
            0,
        )


def test_input_length_mismatch(
    classification_case: tuple,
) -> None:
    """Reject mismatched input and target lengths."""

    _, X, y, _ = classification_case

    with pytest.raises(
        ValueError,
        match="lengths differ",
    ):
        validate_prediction_inputs(
            X,
            y.iloc[:-1],
            len(X),
        )


def test_customer_count_mismatch(
    classification_case: tuple,
) -> None:
    """Reject unexpected validation population sizes."""

    _, X, y, _ = classification_case

    with pytest.raises(
        ValueError,
        match="Unexpected validation customer count",
    ):
        validate_prediction_inputs(
            X,
            y,
            len(X) + 1,
        )


def test_index_misalignment(
    classification_case: tuple,
) -> None:
    """Reject targets with a different index order."""

    _, X, y, _ = classification_case

    with pytest.raises(
        ValueError,
        match="misaligned",
    ):
        validate_prediction_inputs(
            X,
            y.iloc[::-1],
            len(X),
        )


def test_missing_inputs(
    classification_case: tuple,
) -> None:
    """Reject missing feature values."""

    _, X, y, _ = classification_case

    X.iloc[0, 0] = np.nan

    with pytest.raises(
        ValueError,
        match="missing values",
    ):
        validate_prediction_inputs(
            X,
            y,
            len(X),
        )


def test_duplicate_feature_columns(
    classification_case: tuple,
) -> None:
    """Reject duplicate input feature names."""

    _, X, y, _ = classification_case

    duplicated = pd.concat(
        [X, X],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate prediction feature columns",
    ):
        validate_prediction_inputs(
            duplicated,
            y,
            len(X),
        )


def test_classifier_without_probabilities(
    classification_case: tuple,
    regression_case: tuple,
) -> None:
    """Require classifier probability support."""

    _, X, y, record = classification_case

    model, _, _, _ = regression_case

    with pytest.raises(
        TypeError,
        match="does not support probabilities",
    ):
        reproduce_classification(
            model,
            X,
            y,
            record,
        )


def test_verify_saved_classifiers(
    classification_case: tuple,
    tmp_path: Path,
) -> None:
    """Verify a collection of saved classifier artifacts."""

    model, X, y, record = classification_case

    joblib.dump(
        model,
        tmp_path / record["artifact_path"],
    )

    records = pd.DataFrame([record])

    results, probabilities = verify_saved_classifiers(
        records,
        X,
        y,
        tmp_path,
    )

    assert len(results) == 1

    assert results["verified"].all()

    assert set(probabilities) == {
        "logistic_regression"
    }

    assert probabilities[
        "logistic_regression"
    ].shape == (10,)


def test_verify_saved_regressors(
    regression_case: tuple,
    tmp_path: Path,
) -> None:
    """Verify a collection of saved regression artifacts."""

    model, X, y, record = regression_case

    joblib.dump(
        model,
        tmp_path / record["artifact_path"],
    )

    records = pd.DataFrame([record])

    results, predictions = verify_saved_regressors(
        records,
        X,
        y,
        tmp_path,
    )

    assert len(results) == 1

    assert results["verified"].all()

    assert set(predictions) == {
        "regression_1"
    }

    assert predictions[
        "regression_1"
    ].shape == (10,)


def test_empty_classifier_records(
    classification_case: tuple,
    tmp_path: Path,
) -> None:
    """Reject empty classification experiment collections."""

    _, X, y, _ = classification_case

    with pytest.raises(
        ValueError,
        match="No classification experiments",
    ):
        verify_saved_classifiers(
            pd.DataFrame(),
            X,
            y,
            tmp_path,
        )


def test_empty_regression_records(
    regression_case: tuple,
    tmp_path: Path,
) -> None:
    """Reject empty regression experiment collections."""

    _, X, y, _ = regression_case

    with pytest.raises(
        ValueError,
        match="No regression experiments",
    ):
        verify_saved_regressors(
            pd.DataFrame(),
            X,
            y,
            tmp_path,
        )


def test_prediction_inputs_unchanged(
    classification_case: tuple,
) -> None:
    """Ensure prediction verification preserves input data."""

    model, X, y, record = classification_case

    original_X = X.copy(deep=True)

    original_y = y.copy(deep=True)

    original_record = record.copy(deep=True)

    reproduce_classification(
        model,
        X,
        y,
        record,
    )

    pd.testing.assert_frame_equal(
        X,
        original_X,
    )

    pd.testing.assert_series_equal(
        y,
        original_y,
    )

    pd.testing.assert_series_equal(
        record,
        original_record,
    )
