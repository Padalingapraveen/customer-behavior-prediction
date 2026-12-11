"""Integration tests for actual LightGBM PDP analysis."""

import json

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest

from src.explainability.pdp_engine import (
    PDP_COLUMNS,
    build_pdp_table,
    calculate_all_pdp,
    get_pdp_settings,
    plot_partial_dependence,
    summarize_pdp_results,
)

from src.explainability.shap_dataset import (
    load_shap_prepared_data,
)

from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
)

from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


EXPECTED_RESULTS = {
    "numeric__engagement_score": {
        "grid_minimum": 11.2472647702407,
        "grid_maximum": 92.34153902261124,
        "minimum_probability": 0.36778944415392417,
        "maximum_probability": 0.7224290747894088,
        "first_probability": 0.7224290747894088,
        "last_probability": 0.36778944415392417,
        "endpoint_change": -0.3546396306354846,
    },
    "numeric__recency_days": {
        "grid_minimum": 9.0,
        "grid_maximum": 529.0,
        "minimum_probability": 0.4724454223661857,
        "maximum_probability": 0.7093607180280624,
        "first_probability": 0.4724454223661857,
        "last_probability": 0.7079086848496478,
        "endpoint_change": 0.23546326248346205,
    },
    "numeric__purchase_gap_variance": {
        "grid_minimum": 0.0,
        "grid_maximum": 8589.824732540295,
        "minimum_probability": 0.5557560280294462,
        "maximum_probability": 0.6075409834095886,
        "first_probability": 0.5647531413111093,
        "last_probability": 0.6075409834095886,
        "endpoint_change": 0.0427878420984793,
    },
}


@pytest.fixture(scope="module")
def actual_pdp():
    """Calculate actual PDP results with artifact protection."""

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    try:
        settings = get_pdp_settings()

        data = load_shap_prepared_data()

        original_features = (
            data.transformed_features.copy(deep=True)
        )

        original_probabilities = (
            data.probabilities.copy()
        )

        results = calculate_all_pdp(
            data,
            settings,
        )

        table = build_pdp_table(results)

        summary = summarize_pdp_results(results)

        yield {
            "settings": settings,
            "data": data,
            "results": results,
            "table": table,
            "summary": summary,
            "original_features": original_features,
            "original_probabilities": (
                original_probabilities
            ),
        }

    finally:
        verify_file_integrity(protected_hashes)

        assert set(
            get_shap_protected_paths()
        ) == set(protected_paths)


def test_actual_classifier(actual_pdp):
    data = actual_pdp["data"]

    assert type(data.classifier).__name__ == (
        "LGBMClassifier"
    )

    assert list(data.classifier.classes_) == [0, 1]

    assert data.threshold == pytest.approx(0.5)


def test_actual_validation_dataset(actual_pdp):
    data = actual_pdp["data"]

    assert data.transformed_features.shape == (
        784, 60
    )

    assert len(data.customer_ids) == 784

    assert len(set(data.customer_ids)) == 784


def test_actual_baseline_probability(actual_pdp):
    summary = actual_pdp["summary"]

    assert summary["baseline_probability"] == (
        pytest.approx(
            0.5743821489401717,
            abs=1e-12,
            rel=0,
        )
    )


def test_actual_feature_selection(actual_pdp):
    results = actual_pdp["results"]

    assert tuple(
        result.feature for result in results
    ) == tuple(EXPECTED_RESULTS)


def test_actual_grid_counts(actual_pdp):
    results = actual_pdp["results"]

    assert len(results) == 3

    for result in results:
        assert len(result.grid_values) == 50

        assert result.customer_count == 784

        assert (
            np.diff(result.grid_values) > 0
        ).all()


@pytest.mark.parametrize(
    "feature",
    list(EXPECTED_RESULTS),
)
def test_verified_feature_results(
    actual_pdp,
    feature,
):
    summaries = {
        item["feature"]: item
        for item in actual_pdp["summary"]["features"]
    }

    actual = summaries[feature]

    expected = EXPECTED_RESULTS[feature]

    for key, value in expected.items():
        assert actual[key] == pytest.approx(
            value,
            abs=1e-10,
            rel=0,
        )


def test_actual_probability_bounds(actual_pdp):
    for result in actual_pdp["results"]:
        assert np.isfinite(
            result.probabilities
        ).all()

        assert (
            (result.probabilities >= 0)
            & (result.probabilities <= 1)
        ).all()


def test_actual_manual_verification(actual_pdp):
    for result in actual_pdp["results"]:
        np.testing.assert_allclose(
            result.probabilities,
            result.manual_probabilities,
            atol=1e-12,
            rtol=0,
        )

        assert result.max_verification_error <= 1e-12


def test_actual_endpoint_directions(actual_pdp):
    engagement, recency, variance = (
        actual_pdp["results"]
    )

    assert (
        engagement.probabilities[-1]
        < engagement.probabilities[0]
    )

    assert (
        recency.probabilities[-1]
        > recency.probabilities[0]
    )

    assert (
        variance.probabilities[-1]
        > variance.probabilities[0]
    )


def test_actual_zero_variance_preserved(actual_pdp):
    data = actual_pdp["data"]

    variance = data.transformed_features[
        "numeric__purchase_gap_variance"
    ]

    assert int((variance == 0).sum()) == 379

    result = actual_pdp["results"][2]

    assert result.grid_values[0] == 0.0


def test_actual_structured_table(actual_pdp):
    table = actual_pdp["table"]

    assert table.shape == (150, 9)

    assert tuple(table.columns) == PDP_COLUMNS

    assert not table.isna().any().any()

    assert table["customer_count"].eq(784).all()

    assert not table.duplicated(
        subset=["feature", "grid_index"]
    ).any()

    assert table.groupby("feature").size().eq(
        50
    ).all()


def test_actual_table_verification(actual_pdp):
    table = actual_pdp["table"]

    assert (
        table["verification_error"] <= 1e-12
    ).all()

    np.testing.assert_allclose(
        table["mean_churn_probability"],
        table["manual_probability"],
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        table["difference_from_baseline"],
        (
            table["mean_churn_probability"]
            - table["baseline_probability"]
        ),
        atol=1e-12,
        rtol=0,
    )


def test_actual_summary(actual_pdp):
    summary = actual_pdp["summary"]

    assert summary["feature_count"] == 3
    assert summary["customer_count"] == 784
    assert summary["total_grid_points"] == 150

    assert summary["max_verification_error"] <= (
        1e-12
    )

    serialized = json.dumps(
        summary,
        allow_nan=False,
    )

    assert json.loads(serialized) == summary


def test_actual_repeatability(actual_pdp):
    repeated = calculate_all_pdp(
        actual_pdp["data"],
        actual_pdp["settings"],
    )

    repeated_table = build_pdp_table(
        repeated
    )

    pd.testing.assert_frame_equal(
        actual_pdp["table"],
        repeated_table,
        check_exact=True,
    )


def test_actual_feature_preservation(actual_pdp):
    pd.testing.assert_frame_equal(
        actual_pdp["data"].transformed_features,
        actual_pdp["original_features"],
        check_exact=True,
    )


def test_actual_probability_preservation(actual_pdp):
    np.testing.assert_array_equal(
        actual_pdp["data"].probabilities,
        actual_pdp["original_probabilities"],
    )


def test_actual_plot(
    actual_pdp,
    tmp_path,
):
    path = tmp_path / "partial_dependence.png"

    plot_partial_dependence(
        actual_pdp["results"],
        path,
    )

    assert path.is_file()

    assert path.stat().st_size > 0

    image = mpimg.imread(path)

    assert image.ndim == 3

    assert image.shape[0] > 0
    assert image.shape[1] > 0

    assert np.isfinite(image).all()

    assert image.std() > 0


def test_actual_plot_overwrite_protection(
    actual_pdp,
    tmp_path,
):
    path = tmp_path / "partial_dependence.png"

    plot_partial_dependence(
        actual_pdp["results"],
        path,
    )

    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        plot_partial_dependence(
            actual_pdp["results"],
            path,
        )

    assert path.read_bytes() == original