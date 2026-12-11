"""Unit tests for partial dependence analysis."""

from dataclasses import replace
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.explainability.pdp_engine import (
    PDP_COLUMNS,
    PDPFeatureResult,
    PDPSettings,
    build_pdp_table,
    calculate_all_pdp,
    calculate_feature_pdp,
    calculate_manual_pdp,
    get_feature_display_name,
    get_pdp_settings,
    plot_partial_dependence,
    predict_churn_probabilities,
    summarize_pdp_results,
    validate_pdp_data,
    validate_pdp_result,
    validate_pdp_settings,
    validate_probabilities,
    validate_result_collection,
)


@pytest.fixture
def settings():
    """Return valid synthetic PDP settings."""

    return PDPSettings(
        evaluation_partition="validation",
        positive_class=1,
        method="brute",
        grid_resolution=5,
        percentiles=(0.05, 0.95),
        features=(
            "numeric__engagement_score",
            "numeric__recency_days",
        ),
    )


@pytest.fixture
def prepared_data():
    """Return deterministic synthetic classifier data."""

    rng = np.random.default_rng(42)

    features = pd.DataFrame(
        {
            "numeric__engagement_score": rng.uniform(
                0, 100, 120
            ),
            "numeric__recency_days": rng.uniform(
                1, 600, 120
            ),
            "numeric__purchase_gap_variance": rng.uniform(
                0, 5000, 120
            ),
        }
    )

    scores = (
        -0.05 * features["numeric__engagement_score"]
        + 0.01 * features["numeric__recency_days"]
        + rng.normal(0, 0.5, len(features))
    )

    labels = (scores > 0).astype(int)

    classifier = LogisticRegression(
        random_state=42,
        max_iter=2000,
    )

    classifier.fit(features, labels)

    return SimpleNamespace(
        classifier=classifier,
        transformed_features=features,
        feature_names=tuple(features.columns),
        customer_ids=tuple(
            range(1000, 1000 + len(features))
        ),
        probabilities=classifier.predict_proba(
            features
        )[:, 1],
    )


@pytest.fixture
def valid_result():
    """Return a valid synthetic PDP result."""

    return PDPFeatureResult(
        feature="numeric__engagement_score",
        grid_values=np.array([10.0, 50.0, 90.0]),
        probabilities=np.array([0.8, 0.5, 0.2]),
        manual_probabilities=np.array([0.8, 0.5, 0.2]),
        baseline_probability=0.5,
        customer_count=120,
    )


@pytest.fixture
def result_collection(valid_result):
    """Return two compatible PDP results."""

    second = replace(
        valid_result,
        feature="numeric__recency_days",
        probabilities=np.array([0.2, 0.5, 0.8]),
        manual_probabilities=np.array([0.2, 0.5, 0.8]),
    )

    return valid_result, second


def test_valid_settings(settings):
    validate_pdp_settings(settings)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evaluation_partition", "test"),
        ("evaluation_partition", "train"),
        ("positive_class", 0),
        ("positive_class", True),
        ("method", "recursion"),
        ("method", "auto"),
        ("grid_resolution", 1),
        ("grid_resolution", 2.5),
        ("grid_resolution", True),
        ("percentiles", (0.05,)),
        ("percentiles", (0.95, 0.05)),
        ("percentiles", (-0.1, 0.95)),
        ("percentiles", (0.05, 1.1)),
        ("percentiles", (0.5, 0.5)),
        ("percentiles", (np.nan, 0.95)),
        ("percentiles", (0.05, np.inf)),
        ("percentiles", (True, 0.95)),
        ("percentiles", ("0.05", 0.95)),
        ("features", ()),
        ("features", ("numeric__engagement_score",)),
        (
            "features",
            (
                "numeric__a",
                "numeric__b",
                "numeric__c",
                "numeric__d",
            ),
        ),
        (
            "features",
            ("numeric__a", "numeric__a"),
        ),
        (
            "features",
            ("numeric__a", "country"),
        ),
        (
            "features",
            ("numeric__a", "numeric__"),
        ),
        (
            "features",
            ("numeric__a", 123),
        ),
    ],
)
def test_invalid_settings(settings, field, value):
    invalid = replace(
        settings,
        **{field: value},
    )

    with pytest.raises(ValueError):
        validate_pdp_settings(invalid)


def test_configured_settings():
    settings = get_pdp_settings()

    assert settings.evaluation_partition == "validation"
    assert settings.positive_class == 1
    assert settings.method == "brute"
    assert settings.grid_resolution == 50
    assert settings.percentiles == (0.05, 0.95)

    assert settings.features == (
        "numeric__engagement_score",
        "numeric__recency_days",
        "numeric__purchase_gap_variance",
    )


def test_valid_probabilities():
    probabilities = np.array([0.0, 0.5, 1.0])

    result = validate_probabilities(
        probabilities,
        3,
    )

    np.testing.assert_array_equal(
        result,
        probabilities,
    )


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([0.1, 0.2]),
        np.array([[0.1, 0.2, 0.3]]),
        np.array([0.1, np.nan, 0.3]),
        np.array([0.1, np.inf, 0.3]),
        np.array([-0.1, 0.2, 0.3]),
        np.array([0.1, 0.2, 1.1]),
    ],
)
def test_invalid_probabilities(probabilities):
    with pytest.raises(ValueError):
        validate_probabilities(
            probabilities,
            3,
        )


def test_classifier_probabilities(prepared_data):
    probabilities = predict_churn_probabilities(
        prepared_data.classifier,
        prepared_data.transformed_features,
    )

    np.testing.assert_allclose(
        probabilities,
        prepared_data.probabilities,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("classes", "probabilities"),
    [
        ([1, 0], [[0.5, 0.5]]),
        ([0, 1, 2], [[0.2, 0.3, 0.5]]),
        ([0, 1], [[0.5]]),
        ([0, 1], [[np.nan, 0.5]]),
        ([0, 1], [[np.inf, 0.5]]),
        ([0, 1], [[-0.1, 1.1]]),
        ([0, 1], [[0.2, 0.2]]),
    ],
)
def test_invalid_classifier_output(
    classes,
    probabilities,
):
    classifier = SimpleNamespace(
        classes_=np.array(classes),
        predict_proba=lambda _: np.array(probabilities),
    )

    features = pd.DataFrame(
        {"numeric__a": [1.0]}
    )

    with pytest.raises(ValueError):
        predict_churn_probabilities(
            classifier,
            features,
        )


def test_valid_pdp_data(
    prepared_data,
    settings,
):
    baseline = validate_pdp_data(
        prepared_data,
        settings,
    )

    assert baseline == pytest.approx(
        prepared_data.probabilities.mean()
    )


def test_non_dataframe_input(
    prepared_data,
    settings,
):
    prepared_data.transformed_features = (
        prepared_data.transformed_features.to_numpy()
    )

    with pytest.raises(TypeError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_empty_features(
    prepared_data,
    settings,
):
    prepared_data.transformed_features = (
        prepared_data.transformed_features.iloc[:0]
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_duplicate_feature_names(
    prepared_data,
    settings,
):
    features = prepared_data.transformed_features

    features.columns = [
        "numeric__a",
        "numeric__a",
        "numeric__b",
    ]

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_schema_mismatch(
    prepared_data,
    settings,
):
    prepared_data.feature_names = (
        "incorrect_feature",
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_customer_count_mismatch(
    prepared_data,
    settings,
):
    prepared_data.customer_ids = (
        prepared_data.customer_ids[:-1]
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_duplicate_customer_ids(
    prepared_data,
    settings,
):
    prepared_data.customer_ids = (
        (1000,) * len(prepared_data.customer_ids)
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_features(
    prepared_data,
    settings,
    value,
):
    prepared_data.transformed_features.iloc[0, 0] = (
        value
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_missing_configured_feature(
    prepared_data,
    settings,
):
    invalid = replace(
        settings,
        features=(
            "numeric__engagement_score",
            "numeric__missing",
        ),
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            invalid,
        )


def test_constant_feature(
    prepared_data,
    settings,
):
    prepared_data.transformed_features[
        settings.features[0]
    ] = 10.0

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_probability_mismatch(
    prepared_data,
    settings,
):
    prepared_data.probabilities = np.zeros(
        len(prepared_data.customer_ids)
    )

    with pytest.raises(ValueError):
        validate_pdp_data(
            prepared_data,
            settings,
        )


def test_valid_result(valid_result):
    validate_pdp_result(valid_result)

    assert valid_result.max_verification_error == 0

    assert valid_result.probability_range == (
        pytest.approx(0.6)
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("grid_values", np.array([10.0])),
        ("grid_values", np.array([[10.0, 20.0]])),
        ("grid_values", np.array([10.0, np.nan, 90.0])),
        ("grid_values", np.array([10.0, np.inf, 90.0])),
        ("grid_values", np.array([10.0, 10.0, 90.0])),
        ("grid_values", np.array([90.0, 50.0, 10.0])),
        ("probabilities", np.array([0.5])),
        ("probabilities", np.array([0.8, 0.5, 1.2])),
        (
            "manual_probabilities",
            np.array([0.8, 0.5, 0.3]),
        ),
        ("baseline_probability", -0.1),
        ("baseline_probability", 1.1),
        ("baseline_probability", np.nan),
        ("customer_count", 0),
        ("customer_count", -1),
        ("customer_count", 1.5),
        ("customer_count", True),
    ],
)
def test_invalid_result(
    valid_result,
    field,
    value,
):
    invalid = replace(
        valid_result,
        **{field: value},
    )

    with pytest.raises(ValueError):
        validate_pdp_result(invalid)


def test_manual_pdp(
    prepared_data,
    settings,
):
    feature = settings.features[0]

    grid = np.array([10.0, 50.0, 90.0])

    original = (
        prepared_data.transformed_features.copy(
            deep=True
        )
    )

    probabilities = calculate_manual_pdp(
        prepared_data.classifier,
        prepared_data.transformed_features,
        feature,
        grid,
    )

    assert probabilities.shape == (3,)

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert probabilities[0] > probabilities[-1]

    pd.testing.assert_frame_equal(
        original,
        prepared_data.transformed_features,
    )


def test_unknown_manual_feature(prepared_data):
    with pytest.raises(ValueError):
        calculate_manual_pdp(
            prepared_data.classifier,
            prepared_data.transformed_features,
            "unknown_feature",
            np.array([1.0, 2.0]),
        )


@pytest.mark.parametrize(
    "feature",
    [
        "numeric__engagement_score",
        "numeric__recency_days",
    ],
)
def test_calculate_feature_pdp(
    prepared_data,
    settings,
    feature,
):
    result = calculate_feature_pdp(
        prepared_data,
        settings,
        feature,
    )

    assert result.feature == feature
    assert len(result.grid_values) == 5
    assert result.customer_count == 120
    assert result.max_verification_error <= 1e-12

    validate_pdp_result(result)


def test_unconfigured_feature(
    prepared_data,
    settings,
):
    with pytest.raises(ValueError):
        calculate_feature_pdp(
            prepared_data,
            settings,
            "numeric__purchase_gap_variance",
        )


def test_calculate_all_pdp(
    prepared_data,
    settings,
):
    results = calculate_all_pdp(
        prepared_data,
        settings,
    )

    assert len(results) == 2

    assert tuple(
        result.feature for result in results
    ) == settings.features


def test_deterministic_pdp(
    prepared_data,
    settings,
):
    first = build_pdp_table(
        calculate_all_pdp(
            prepared_data,
            settings,
        )
    )

    second = build_pdp_table(
        calculate_all_pdp(
            prepared_data,
            settings,
        )
    )

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=True,
    )


def test_original_data_preserved(
    prepared_data,
    settings,
):
    original = (
        prepared_data.transformed_features.copy(
            deep=True
        )
    )

    probabilities = (
        prepared_data.probabilities.copy()
    )

    calculate_all_pdp(
        prepared_data,
        settings,
    )

    pd.testing.assert_frame_equal(
        original,
        prepared_data.transformed_features,
        check_exact=True,
    )

    np.testing.assert_array_equal(
        probabilities,
        prepared_data.probabilities,
    )


def test_valid_result_collection(result_collection):
    validate_result_collection(result_collection)


def test_empty_result_collection():
    with pytest.raises(ValueError):
        validate_result_collection(())


def test_duplicate_result_features(valid_result):
    with pytest.raises(ValueError):
        validate_result_collection(
            (valid_result, valid_result)
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("baseline_probability", 0.7),
        ("customer_count", 121),
    ],
)
def test_inconsistent_result_collection(
    result_collection,
    field,
    value,
):
    first, second = result_collection

    invalid = replace(
        second,
        **{field: value},
    )

    with pytest.raises(ValueError):
        validate_result_collection(
            (first, invalid)
        )


def test_build_pdp_table(result_collection):
    table = build_pdp_table(
        result_collection
    )

    assert table.shape == (6, 9)

    assert tuple(table.columns) == PDP_COLUMNS

    assert not table.isna().any().any()

    assert table["verification_error"].eq(0).all()

    assert table["customer_count"].eq(120).all()

    assert table["grid_index"].tolist() == [
        0, 1, 2, 0, 1, 2
    ]

    np.testing.assert_allclose(
        table["difference_from_baseline"],
        table["mean_churn_probability"] - 0.5,
    )


def test_summarize_pdp_results(result_collection):
    summary = summarize_pdp_results(
        result_collection
    )

    assert summary["feature_count"] == 2
    assert summary["customer_count"] == 120
    assert summary["total_grid_points"] == 6
    assert summary["baseline_probability"] == 0.5
    assert summary["max_verification_error"] == 0

    first, second = summary["features"]

    assert first["endpoint_change"] == (
        pytest.approx(-0.6)
    )

    assert second["endpoint_change"] == (
        pytest.approx(0.6)
    )

    assert first["probability_range"] == (
        pytest.approx(0.6)
    )


@pytest.mark.parametrize(
    ("feature", "expected"),
    [
        (
            "numeric__engagement_score",
            "Engagement Score",
        ),
        (
            "numeric__recency_days",
            "Recency Days",
        ),
        (
            "numeric__purchase_gap_variance",
            "Purchase Gap Variance",
        ),
    ],
)
def test_feature_display_name(feature, expected):
    assert get_feature_display_name(
        feature
    ) == expected


def test_plot_generation(
    result_collection,
    tmp_path,
):
    path = tmp_path / "partial_dependence.png"

    previous_figures = plt.get_fignums()

    plot_partial_dependence(
        result_collection,
        path,
    )

    assert path.is_file()

    assert path.stat().st_size > 0

    assert path.read_bytes()[:8] == (
        b"\x89PNG\r\n\x1a\n"
    )

    assert plt.get_fignums() == previous_figures


def test_plot_overwrite_protection(
    result_collection,
    tmp_path,
):
    path = tmp_path / "existing.png"

    original = b"protected existing file"

    path.write_bytes(original)

    with pytest.raises(FileExistsError):
        plot_partial_dependence(
            result_collection,
            path,
        )

    assert path.read_bytes() == original


def test_invalid_plot_extension(
    result_collection,
    tmp_path,
):
    with pytest.raises(ValueError):
        plot_partial_dependence(
            result_collection,
            tmp_path / "invalid.jpg",
        )


def test_plot_failure_cleanup(
    result_collection,
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "failed.png"

    previous_figures = plt.get_fignums()

    def fail_save(*args, **kwargs):
        raise RuntimeError("Simulated save failure")

    monkeypatch.setattr(
        "matplotlib.figure.Figure.savefig",
        fail_save,
    )

    with pytest.raises(RuntimeError):
        plot_partial_dependence(
            result_collection,
            path,
        )

    assert not path.exists()

    assert plt.get_fignums() == previous_figures


def test_invalid_png_cleanup(
    result_collection,
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "invalid.png"

    def invalid_save(self, file, **kwargs):
        file.write(b"invalid image")

    monkeypatch.setattr(
        "matplotlib.figure.Figure.savefig",
        invalid_save,
    )

    with pytest.raises(RuntimeError):
        plot_partial_dependence(
            result_collection,
            path,
        )

    assert not path.exists()