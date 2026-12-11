"""Unit tests for Day 15 explanation artifact persistence."""

import csv
import json

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.explainability.explanation_persistence import (
    ARTIFACT_SCHEMA,
    COMPARISON_COLUMNS,
    LIME_COLUMNS,
    OPTIONAL_COMPARISON_COLUMNS,
    build_comparison_table,
    build_lime_table,
    csv_field,
    get_explanation_paths,
    save_explanation_csv,
    save_explanation_json,
    validate_explanation_destinations,
    validate_explanation_paths,
    validate_explanation_table,
    verify_explanation_artifacts,
)
from src.explainability.lime_comparison import (
    CustomerExplanationComparison,
    FeatureComparison,
)
from src.explainability.lime_engine import (
    LimeCustomerExplanation,
    LimeFeatureContribution,
)


@pytest.fixture
def paths(tmp_path):
    """Return isolated explanation destinations."""
    return get_explanation_paths(tmp_path)


@pytest.fixture
def lime_result():
    """Return a synthetic customer explanation."""

    contribution = LimeFeatureContribution(
        rank=1,
        feature_index=0,
        feature_name="numeric__recency_days",
        feature_value=30.0,
        rule="recency_days <= 40",
        weight=-0.2,
        direction="decreases_churn_score",
    )

    return LimeCustomerExplanation(
        customer_id=101,
        risk_type="low_risk",
        row_index=0,
        churn_probability=0.2,
        predicted_class=0,
        threshold=0.5,
        local_prediction=0.3,
        local_predicted_class=0,
        classification_agreement=True,
        intercept=0.5,
        fidelity_r2=0.8,
        approximation_error=0.1,
        reconstruction_error=0.0,
        num_samples=5000,
        contributions=(contribution,),
    )


@pytest.fixture
def comparison_result():
    """Return synthetic aligned feature comparisons."""

    features = (
        FeatureComparison(
            feature_name="recency",
            shap_rank=1,
            lime_rank=1,
            shap_value=-0.5,
            lime_weight=-0.2,
            membership="shared",
            direction_agreement=True,
        ),
        FeatureComparison(
            feature_name="engagement",
            shap_rank=2,
            lime_rank=None,
            shap_value=0.4,
            lime_weight=None,
            membership="shap_only",
            direction_agreement=None,
        ),
        FeatureComparison(
            feature_name="frequency",
            shap_rank=None,
            lime_rank=2,
            shap_value=None,
            lime_weight=0.1,
            membership="lime_only",
            direction_agreement=None,
        ),
    )

    return CustomerExplanationComparison(
        customer_id=101,
        risk_type="low_risk",
        churn_probability=0.2,
        top_k=2,
        shap_feature_count=2,
        lime_feature_count=2,
        overlap_count=1,
        overlap_percentage=50.0,
        jaccard_similarity=1 / 3,
        comparable_direction_count=1,
        matching_direction_count=1,
        direction_agreement_percentage=100.0,
        rank_correlation=None,
        shap_dominant_feature="recency",
        lime_dominant_feature="recency",
        dominant_feature_agreement=True,
        lime_fidelity_r2=0.8,
        lime_approximation_error=0.1,
        lime_classification_agreement=True,
        features=features,
    )


# ============================================================
# ARTIFACT PATH VALIDATION
# ============================================================


def test_artifact_count(paths):
    """Verify all seven configured artifact paths."""
    assert len(paths) == 7
    assert set(paths) == set(ARTIFACT_SCHEMA)


def test_artifact_extensions(paths):
    """Verify configured artifact extensions."""

    for key, path in paths.items():
        assert path.suffix == ARTIFACT_SCHEMA[key][2]


def test_artifact_section_directories(paths):
    """Verify separate explanation section directories."""

    assert paths["lime_explanations"].parent.name == "lime"
    assert paths["pdp_values"].parent.name == "pdp"
    assert paths["business_explanations"].parent.name == "business"


def test_official_paths():
    """Resolve official paths without writing artifacts."""

    paths = get_explanation_paths()

    assert len(paths) == 7

    validate_explanation_paths(paths)


def test_valid_destinations(paths):
    """Accept unused artifact destinations."""

    validate_explanation_destinations(paths)

    assert not any(path.exists() for path in paths.values())


def test_missing_artifact_key(paths):
    """Reject incomplete artifact mappings."""

    paths.pop("lime_metadata")

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_extra_artifact_key(paths, tmp_path):
    """Reject unexpected artifact mappings."""

    paths["unexpected"] = tmp_path / "unexpected.json"

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_invalid_path_type(paths):
    """Reject string paths."""

    paths["lime_metadata"] = str(paths["lime_metadata"])

    with pytest.raises(TypeError):
        validate_explanation_paths(paths)


def test_invalid_extension(paths):
    """Reject incorrect artifact extensions."""

    paths["lime_metadata"] = paths[
        "lime_metadata"
    ].with_suffix(".txt")

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_duplicate_destinations(paths):
    """Reject duplicate artifact destinations."""

    paths["lime_comparison"] = paths["lime_explanations"]

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_split_section_directory(paths, tmp_path):
    """Reject artifacts from one section in separate directories."""

    paths["lime_metadata"] = tmp_path / "other" / "metadata.json"

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_shared_section_directory(paths):
    """Reject multiple sections sharing one directory."""

    root = paths["lime_metadata"].parent

    paths["business_explanations"] = root / "business.json"

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_parent_is_file(paths):
    """Reject a file used as an artifact parent directory."""

    parent = paths["lime_metadata"].parent

    parent.write_text("not a directory", encoding="utf-8")

    with pytest.raises(ValueError):
        validate_explanation_paths(paths)


def test_existing_destination(paths):
    """Reject an existing artifact destination."""

    path = paths["lime_metadata"]

    path.parent.mkdir(parents=True)

    path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError):
        validate_explanation_destinations(paths)


# ============================================================
# TABLE VALIDATION
# ============================================================


def test_valid_table():
    """Accept a valid explanation table."""

    frame = pd.DataFrame({
        "customer_id": [101, 102],
        "weight": [-0.2, 0.3],
    })

    validate_explanation_table(
        frame,
        ("customer_id", "weight"),
        ("customer_id",),
    )


def test_invalid_table_type():
    """Reject non-DataFrame inputs."""

    with pytest.raises(TypeError):
        validate_explanation_table(
            [],
            ("customer_id",),
            ("customer_id",),
        )


def test_empty_table():
    """Reject empty explanation tables."""

    with pytest.raises(ValueError):
        validate_explanation_table(
            pd.DataFrame(columns=["customer_id"]),
            ("customer_id",),
            ("customer_id",),
        )


def test_table_schema_mismatch():
    """Reject unexpected table schemas."""

    frame = pd.DataFrame({"wrong": [101]})

    with pytest.raises(ValueError):
        validate_explanation_table(
            frame,
            ("customer_id",),
            ("customer_id",),
        )


def test_duplicate_table_records():
    """Reject duplicate record identifiers."""

    frame = pd.DataFrame({"customer_id": [101, 101]})

    with pytest.raises(ValueError):
        validate_explanation_table(
            frame,
            ("customer_id",),
            ("customer_id",),
        )


@pytest.mark.parametrize(
    "value",
    [None, np.nan, np.inf, -np.inf, "", "   "],
)
def test_invalid_required_field(value):
    """Reject invalid required values."""

    frame = pd.DataFrame({
        "customer_id": [101],
        "weight": [value],
    })

    with pytest.raises(ValueError):
        validate_explanation_table(
            frame,
            ("customer_id", "weight"),
            ("customer_id",),
        )


def test_optional_empty_field():
    """Preserve an explicitly absent optional value."""

    frame = pd.DataFrame({
        "customer_id": [101],
        "weight": [""],
    })

    validate_explanation_table(
        frame,
        ("customer_id", "weight"),
        ("customer_id",),
        ("weight",),
    )


def test_optional_null_rejected():
    """Require explicit empty strings instead of nulls."""

    frame = pd.DataFrame({
        "customer_id": [101],
        "weight": [None],
    })

    with pytest.raises(ValueError):
        validate_explanation_table(
            frame,
            ("customer_id", "weight"),
            ("customer_id",),
            ("weight",),
        )


# ============================================================
# LIME TABLE GENERATION
# ============================================================


def test_lime_table_schema(lime_result):
    """Verify the complete LIME artifact schema."""

    frame = build_lime_table((lime_result,))

    assert tuple(frame.columns) == LIME_COLUMNS
    assert frame.shape == (1, 21)


def test_lime_table_values(lime_result):
    """Preserve customer and contribution values."""

    row = build_lime_table((lime_result,)).iloc[0]

    assert row["customer_id"] == 101
    assert row["rank"] == 1
    assert row["weight"] == -0.2
    assert row["fidelity_r2"] == 0.8
    assert bool(row["classification_agreement"])


def test_lime_empty_results():
    """Reject missing LIME results."""

    with pytest.raises(ValueError):
        build_lime_table(())


def test_lime_invalid_result_type():
    """Reject unsupported LIME result objects."""

    with pytest.raises(TypeError):
        build_lime_table(({},))


def test_lime_duplicate_customer(lime_result):
    """Reject duplicate customer explanations."""

    with pytest.raises(ValueError):
        build_lime_table((lime_result, lime_result))


def test_lime_missing_contributions(lime_result):
    """Reject explanations without contributions."""

    result = replace(lime_result, contributions=())

    with pytest.raises(ValueError):
        build_lime_table((result,))


def test_lime_invalid_rank(lime_result):
    """Reject incorrect contribution ordering."""

    contribution = replace(
        lime_result.contributions[0],
        rank=2,
    )

    result = replace(
        lime_result,
        contributions=(contribution,),
    )

    with pytest.raises(ValueError):
        build_lime_table((result,))


# ============================================================
# SHAP-LIME COMPARISON TABLE
# ============================================================


def test_comparison_schema(comparison_result):
    """Verify the complete comparison artifact schema."""

    frame = build_comparison_table((comparison_result,))

    assert tuple(frame.columns) == COMPARISON_COLUMNS
    assert frame.shape == (3, 26)


def test_comparison_optional_fields(comparison_result):
    """Preserve missing contributions as empty strings."""

    frame = build_comparison_table((comparison_result,))

    assert frame.loc[1, "lime_weight"] == ""
    assert frame.loc[1, "lime_rank"] == ""
    assert frame.loc[2, "shap_value"] == ""
    assert frame.loc[2, "shap_rank"] == ""
    assert frame.loc[1, "direction_agreement"] == ""
    assert frame.loc[2, "direction_agreement"] == ""
    assert (frame["rank_correlation"] == "").all()


def test_comparison_required_values(comparison_result):
    """Preserve real contribution values."""

    frame = build_comparison_table((comparison_result,))

    assert frame.loc[0, "shap_value"] == -0.5
    assert frame.loc[0, "lime_weight"] == -0.2
    assert bool(frame.loc[0, "direction_agreement"])


def test_comparison_no_nulls(comparison_result):
    """Ensure absent evidence does not become NaN."""

    frame = build_comparison_table((comparison_result,))

    assert not frame.isna().any().any()

    validate_explanation_table(
        frame,
        COMPARISON_COLUMNS,
        ("customer_id", "feature_name"),
        OPTIONAL_COMPARISON_COLUMNS,
    )


def test_comparison_empty_results():
    """Reject missing comparison results."""

    with pytest.raises(ValueError):
        build_comparison_table(())


def test_comparison_invalid_type():
    """Reject unsupported comparison objects."""

    with pytest.raises(TypeError):
        build_comparison_table(({},))


def test_comparison_duplicate_customer(comparison_result):
    """Reject duplicate comparison customers."""

    with pytest.raises(ValueError):
        build_comparison_table(
            (comparison_result, comparison_result)
        )


def test_comparison_missing_features(comparison_result):
    """Reject empty feature comparisons."""

    result = replace(comparison_result, features=())

    with pytest.raises(ValueError):
        build_comparison_table((result,))


@pytest.mark.parametrize(
    "changes",
    [
        {"membership": "invalid"},
        {"shap_rank": None},
        {"lime_weight": None},
        {"membership": "shap_only"},
        {
            "membership": "lime_only",
            "shap_rank": None,
            "shap_value": None,
            "direction_agreement": True,
        },
    ],
)
def test_invalid_comparison_feature(comparison_result, changes):
    """Reject inconsistent feature evidence."""

    feature = replace(
        comparison_result.features[0],
        **changes,
    )

    result = replace(
        comparison_result,
        features=(feature,),
    )

    with pytest.raises(ValueError):
        build_comparison_table((result,))


# ============================================================
# SCALAR SERIALIZATION
# ============================================================


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (101, "101"),
        (-10, "-10"),
        (0.25, "0.25"),
        (-0.5, "-0.5"),
        (True, "True"),
        (False, "False"),
        ("", ""),
        ("00123", "00123"),
        ("NA", "NA"),
        (np.int64(10), "10"),
        (np.float64(0.5), "0.5"),
        (np.bool_(True), "True"),
    ],
)
def test_csv_scalar(value, expected):
    """Verify supported scalar serialization."""

    assert csv_field(value) == expected


@pytest.mark.parametrize(
    "value",
    [None, np.nan, np.inf, -np.inf, [], {}, pd.NA],
)
def test_invalid_csv_scalar(value):
    """Reject unsupported or non-finite values."""

    with pytest.raises(ValueError):
        csv_field(value)


def test_csv_float_precision():
    """Preserve a full-precision floating-point value."""

    value = 0.4975657713049483

    assert float(csv_field(value)) == value


# ============================================================
# CSV PERSISTENCE
# ============================================================


def test_csv_roundtrip(paths, comparison_result):
    """Verify mixed numerical and optional CSV values."""

    frame = build_comparison_table((comparison_result,))

    destination = save_explanation_csv(
        frame,
        paths["lime_comparison"],
    )

    restored = pd.read_csv(
        destination,
        dtype=str,
        keep_default_na=False,
    )

    assert restored.shape == frame.shape

    assert restored.loc[0, "shap_value"] == "-0.5"
    assert restored.loc[0, "direction_agreement"] == "True"
    assert restored.loc[1, "lime_weight"] == ""
    assert restored.loc[2, "shap_value"] == ""


def test_csv_special_characters(paths):
    """Preserve commas, quotes, newlines and Unicode."""

    value = 'Customer, "example"\nSecond line — café'

    frame = pd.DataFrame({
        "identifier": ["00123"],
        "description": [value],
        "literal": ["NA"],
    })

    destination = save_explanation_csv(
        frame,
        paths["lime_explanations"],
    )

    with destination.open(
        encoding="utf-8",
        newline="",
    ) as stream:
        restored = list(csv.reader(stream))

    assert restored == [
        ["identifier", "description", "literal"],
        ["00123", value, "NA"],
    ]


def test_csv_overwrite_protection(paths):
    """Reject overwrites without changing existing bytes."""

    frame = pd.DataFrame({"value": [1.0]})

    path = save_explanation_csv(
        frame,
        paths["lime_explanations"],
    )

    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        save_explanation_csv(frame, path)

    assert path.read_bytes() == original


def test_csv_temporary_cleanup(paths):
    """Remove temporary staging files after success."""

    path = save_explanation_csv(
        pd.DataFrame({"value": [1.0]}),
        paths["lime_explanations"],
    )

    assert list(path.parent.iterdir()) == [path]


def test_csv_invalid_frame_type(paths):
    """Reject unsupported CSV inputs."""

    with pytest.raises(TypeError):
        save_explanation_csv(
            [],
            paths["lime_explanations"],
        )


def test_csv_empty_frame(paths):
    """Reject empty CSV artifacts."""

    with pytest.raises(ValueError):
        save_explanation_csv(
            pd.DataFrame(),
            paths["lime_explanations"],
        )


def test_csv_duplicate_columns(paths):
    """Reject duplicate column names."""

    frame = pd.DataFrame(
        [[1, 2]],
        columns=["value", "value"],
    )

    with pytest.raises(ValueError):
        save_explanation_csv(
            frame,
            paths["lime_explanations"],
        )


@pytest.mark.parametrize("column", ["", "   ", 123])
def test_csv_invalid_column(paths, column):
    """Reject invalid CSV column names."""

    frame = pd.DataFrame([[1]], columns=[column])

    with pytest.raises(ValueError):
        save_explanation_csv(
            frame,
            paths["lime_explanations"],
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_csv_nonfinite_rejection(paths, value):
    """Reject invalid data without publishing artifacts."""

    path = paths["lime_explanations"]

    frame = pd.DataFrame({"value": [value]})

    with pytest.raises(ValueError):
        save_explanation_csv(frame, path)

    assert not path.exists()


def test_csv_wrong_extension(tmp_path):
    """Reject invalid CSV destination extensions."""

    with pytest.raises(ValueError):
        save_explanation_csv(
            pd.DataFrame({"value": [1]}),
            tmp_path / "artifact.txt",
        )


# ============================================================
# JSON PERSISTENCE
# ============================================================


def test_json_roundtrip(paths):
    """Preserve strict JSON data types."""

    payload = {
        "customer_id": 101,
        "probability": 0.4975657713049483,
        "agreement": False,
        "rank_correlation": None,
        "description": "Customer café",
    }

    path = save_explanation_json(
        payload,
        paths["lime_metadata"],
    )

    restored = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert restored == payload
    assert restored["agreement"] is False
    assert restored["rank_correlation"] is None


@pytest.mark.parametrize("payload", [{}, [], None])
def test_json_invalid_payload(paths, payload):
    """Reject empty or unsupported JSON payloads."""

    with pytest.raises(ValueError):
        save_explanation_json(
            payload,
            paths["lime_metadata"],
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_json_nonfinite_rejection(paths, value):
    """Reject non-standard JSON numerical values."""

    path = paths["lime_metadata"]

    with pytest.raises(ValueError):
        save_explanation_json(
            {"value": value},
            path,
        )

    assert not path.exists()


def test_json_overwrite_protection(paths):
    """Preserve existing JSON artifacts."""

    path = save_explanation_json(
        {"customer_id": 101},
        paths["lime_metadata"],
    )

    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        save_explanation_json(
            {"customer_id": 102},
            path,
        )

    assert path.read_bytes() == original


def test_json_wrong_extension(tmp_path):
    """Reject invalid JSON destination extensions."""

    with pytest.raises(ValueError):
        save_explanation_json(
            {"value": 1},
            tmp_path / "artifact.txt",
        )


# ============================================================
# ARTIFACT COLLECTION VERIFICATION
# ============================================================


def test_missing_artifact_rejected(paths):
    """Reject an incomplete artifact collection."""

    with pytest.raises(
        RuntimeError,
        match="Missing or invalid artifact",
    ):
        verify_explanation_artifacts(paths)