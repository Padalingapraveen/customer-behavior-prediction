
"""Tests for SHAP artifact persistence."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.explainability.shap_persistence import (
    ARTIFACT_SUFFIXES,
    get_shap_paths,
    validate_shap_paths,
    validate_new_destination,
    save_shap_csv,
    save_shap_json,
    verify_shap_artifact,
    verify_shap_artifacts,
)


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Return a small valid explanation table."""

    return pd.DataFrame({
        "customer_id": [1001, 1002],
        "feature": ["recency", "frequency"],
        "shap_value": [0.25, -0.35],
    })


def test_configured_paths(tmp_path):
    paths = get_shap_paths(tmp_path)

    assert len(paths) == 9
    assert set(paths) == set(ARTIFACT_SUFFIXES)

    for key, path in paths.items():
        assert path.parent == tmp_path
        assert path.suffix == ARTIFACT_SUFFIXES[key]


def test_default_paths():
    paths = get_shap_paths()

    assert paths["metadata"].parent.name == "shap"
    assert paths["metadata"].parent.parent.name == (
        "explainability"
    )


def test_missing_artifact_key(tmp_path):
    paths = get_shap_paths(tmp_path)
    paths.pop("metadata")

    with pytest.raises(ValueError):
        validate_shap_paths(paths)


def test_invalid_path_type(tmp_path):
    paths = get_shap_paths(tmp_path)
    paths["metadata"] = "metadata.json"

    with pytest.raises(TypeError):
        validate_shap_paths(paths)


def test_invalid_extension(tmp_path):
    paths = get_shap_paths(tmp_path)
    paths["metadata"] = tmp_path / "metadata.csv"

    with pytest.raises(ValueError):
        validate_shap_paths(paths)


def test_duplicate_paths(tmp_path):
    paths = get_shap_paths(tmp_path)

    paths["customer_values"] = paths["global_importance"]

    with pytest.raises(ValueError):
        validate_shap_paths(paths)


def test_different_directories(tmp_path):
    paths = get_shap_paths(tmp_path)

    paths["metadata"] = (
        tmp_path / "other" / "metadata.json"
    )

    with pytest.raises(ValueError):
        validate_shap_paths(paths)


def test_invalid_destination_suffix(tmp_path):
    with pytest.raises(ValueError):
        validate_new_destination(
            tmp_path / "file.txt",
            ".csv",
        )


def test_csv_roundtrip(tmp_path, sample_frame):
    path = tmp_path / "values.csv"

    assert save_shap_csv(sample_frame, path) == path

    restored = pd.read_csv(
        path,
        float_precision="round_trip",
    )

    pd.testing.assert_frame_equal(
        sample_frame,
        restored,
    )

    verify_shap_artifact(path)


def test_csv_overwrite_prevention(tmp_path, sample_frame):
    path = tmp_path / "values.csv"

    path.write_text("protected", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_shap_csv(sample_frame, path)

    assert path.read_text(encoding="utf-8") == "protected"


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_csv_values(tmp_path, value):
    path = tmp_path / "invalid.csv"

    with pytest.raises(ValueError):
        save_shap_csv(
            pd.DataFrame({"value": [value]}),
            path,
        )

    assert not path.exists()
    assert not list(tmp_path.iterdir())


def test_empty_csv(tmp_path):
    path = tmp_path / "empty.csv"

    with pytest.raises(ValueError):
        save_shap_csv(pd.DataFrame(), path)

    assert not path.exists()


def test_json_roundtrip(tmp_path):
    path = tmp_path / "metadata.json"

    metadata = {
        "customer_count": 3,
        "model": "lightgbm",
        "verified": True,
    }

    assert save_shap_json(metadata, path) == path

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == metadata

    verify_shap_artifact(path)


def test_json_overwrite_prevention(tmp_path):
    path = tmp_path / "metadata.json"

    path.write_text("protected", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_shap_json({"valid": True}, path)

    assert path.read_text(encoding="utf-8") == "protected"


def test_invalid_json(tmp_path):
    path = tmp_path / "metadata.json"

    with pytest.raises(ValueError):
        save_shap_json({"value": float("nan")}, path)

    assert not path.exists()
    assert not list(tmp_path.iterdir())


def test_missing_artifact(tmp_path):
    with pytest.raises(RuntimeError):
        verify_shap_artifact(tmp_path / "missing.csv")


def test_empty_artifact(tmp_path):
    path = tmp_path / "empty.csv"
    path.touch()

    with pytest.raises(RuntimeError):
        verify_shap_artifact(path)


def test_valid_png(tmp_path):
    path = tmp_path / "plot.png"

    figure, axis = plt.subplots()

    try:
        axis.plot([1, 2, 3], [3, 1, 2])
        figure.savefig(path)
    finally:
        plt.close(figure)

    verify_shap_artifact(path)


def test_invalid_png(tmp_path):
    path = tmp_path / "invalid.png"
    path.write_bytes(b"not a png")

    with pytest.raises(RuntimeError):
        verify_shap_artifact(path)


def test_valid_html(tmp_path):
    path = tmp_path / "force.html"

    path.write_text(
        "<html><script>SHAP</script></html>",
        encoding="utf-8",
    )

    verify_shap_artifact(path)


def test_invalid_html(tmp_path):
    path = tmp_path / "invalid.html"
    path.write_text("<html>invalid</html>", encoding="utf-8")

    with pytest.raises(RuntimeError):
        verify_shap_artifact(path)


def test_empty_csv_content(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("customer_id\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        verify_shap_artifact(path)


def test_nonfinite_csv_content(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("value\ninf\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        verify_shap_artifact(path)


def test_invalid_json_content(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(RuntimeError):
        verify_shap_artifact(path)


def test_nonstandard_json_constant(tmp_path):
    path = tmp_path / "metadata.json"

    path.write_text(
        '{"value": NaN}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        verify_shap_artifact(path)


def test_unsupported_artifact(tmp_path):
    path = tmp_path / "artifact.txt"
    path.write_text("content", encoding="utf-8")

    with pytest.raises(ValueError):
        verify_shap_artifact(path)


def test_verify_complete_collection(tmp_path, sample_frame):
    paths = get_shap_paths(tmp_path)

    for path in paths.values():

        if path.suffix == ".csv":
            save_shap_csv(sample_frame, path)

        elif path.suffix == ".json":
            save_shap_json({"verified": True}, path)

        elif path.suffix == ".html":
            path.write_text(
                "<html><script>SHAP</script></html>",
                encoding="utf-8",
            )

        else:
            figure, axis = plt.subplots()

            try:
                axis.plot([1, 2], [2, 1])
                figure.savefig(path)
            finally:
                plt.close(figure)

    verify_shap_artifacts(paths)
