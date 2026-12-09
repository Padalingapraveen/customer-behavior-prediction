
"""Tests for ANN artifact persistence and restoration."""

import joblib
import numpy as np
import pytest
import torch

from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.ann_model import build_ann

from src.models.ann_persistence import (
    get_ann_paths,
    load_ann_model,
    load_ann_preprocessor,
    save_ann_model,
    save_ann_preprocessor,
    validate_artifact_path,
    validate_input_dim,
    validate_state_dict,
)


@pytest.fixture
def model():
    """Create a deterministic ANN model."""

    torch.manual_seed(42)

    network = build_ann(5)

    network.eval()

    return network


@pytest.fixture
def fitted_preprocessor() -> Pipeline:
    """Create a fitted numerical preprocessing pipeline."""

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
        ]
    )

    features = np.arange(
        50,
        dtype=float,
    ).reshape(10, 5)

    pipeline.fit(features)

    return pipeline


def test_configured_artifact_paths(
    tmp_path,
) -> None:

    paths = get_ann_paths(tmp_path)

    assert paths["model"] == (
        tmp_path / "ann_churn.pt"
    )

    assert paths["preprocessor"] == (
        tmp_path / "ann_preprocessor.joblib"
    )

    assert len(paths) == 8

    assert len(set(paths.values())) == 8


def test_default_artifact_directory() -> None:

    paths = get_ann_paths()

    assert paths["model"].parent.name == "ann"

    assert paths["model"].parent.parent.name == (
        "models_artifacts"
    )


@pytest.mark.parametrize(
    "input_dim",
    [0, -1, True, 1.5, "5", None],
)
def test_invalid_input_dimension(
    input_dim,
) -> None:

    with pytest.raises(ValueError):

        validate_input_dim(input_dim)


def test_valid_input_dimension() -> None:

    validate_input_dim(5)


def test_invalid_artifact_suffix(
    tmp_path,
) -> None:

    with pytest.raises(ValueError):

        validate_artifact_path(
            tmp_path / "model.txt",
            ".pt",
        )


def test_missing_artifact(
    tmp_path,
) -> None:

    with pytest.raises(FileNotFoundError):

        validate_artifact_path(
            tmp_path / "missing.pt",
            ".pt",
            must_exist=True,
        )


def test_directory_as_artifact(
    tmp_path,
) -> None:

    path = tmp_path / "directory.pt"

    path.mkdir()

    with pytest.raises(ValueError):

        validate_artifact_path(
            path,
            ".pt",
        )


def test_empty_model_state() -> None:

    with pytest.raises(ValueError):

        validate_state_dict({})


def test_invalid_state_value() -> None:

    with pytest.raises(ValueError):

        validate_state_dict(
            {"weight": "invalid"}
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_non_finite_model_state(
    value,
) -> None:

    with pytest.raises(FloatingPointError):

        validate_state_dict(
            {
                "weight": torch.tensor([value]),
            }
        )


def test_save_model(
    model,
    tmp_path,
) -> None:

    path = tmp_path / "ann_churn.pt"

    result = save_ann_model(
        model,
        path,
        input_dim=5,
    )

    assert result == path

    assert path.is_file()

    assert path.stat().st_size > 0


def test_nested_output_directory(
    model,
    tmp_path,
) -> None:

    path = (
        tmp_path
        / "nested"
        / "ann"
        / "model.pt"
    )

    save_ann_model(model, path, 5)

    assert path.is_file()


def test_model_state_restoration(
    model,
    tmp_path,
) -> None:

    path = tmp_path / "model.pt"

    save_ann_model(model, path, 5)

    restored = load_ann_model(path, 5)

    assert not restored.training

    for name, value in model.state_dict().items():

        assert torch.equal(
            value,
            restored.state_dict()[name],
        )


def test_prediction_restoration(
    model,
    tmp_path,
) -> None:

    inputs = torch.randn(32, 5)

    with torch.inference_mode():

        expected = model(inputs)

    path = tmp_path / "model.pt"

    save_ann_model(model, path, 5)

    restored = load_ann_model(path, 5)

    with torch.inference_mode():

        actual = restored(inputs)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
    )


def test_incompatible_architecture(
    model,
    tmp_path,
) -> None:

    path = tmp_path / "model.pt"

    save_ann_model(model, path, 5)

    with pytest.raises(RuntimeError):

        load_ann_model(path, 6)


def test_non_finite_model_rejected(
    model,
    tmp_path,
) -> None:

    with torch.no_grad():

        next(model.parameters()).fill_(
            float("nan")
        )

    path = tmp_path / "model.pt"

    with pytest.raises(FloatingPointError):

        save_ann_model(model, path, 5)

    assert not path.exists()


def test_failed_save_preserves_existing_model(
    model,
    tmp_path,
) -> None:

    path = tmp_path / "model.pt"

    save_ann_model(model, path, 5)

    original = path.read_bytes()

    with pytest.raises(RuntimeError):

        save_ann_model(
            model,
            path,
            input_dim=6,
        )

    assert path.read_bytes() == original


def test_save_preprocessor(
    fitted_preprocessor,
    tmp_path,
) -> None:

    path = tmp_path / "preprocessor.joblib"

    result = save_ann_preprocessor(
        fitted_preprocessor,
        path,
    )

    assert result == path

    assert path.is_file()

    assert path.stat().st_size > 0


def test_preprocessor_transformation_restored(
    fitted_preprocessor,
    tmp_path,
) -> None:

    features = np.arange(
        25,
        dtype=float,
    ).reshape(5, 5)

    expected = fitted_preprocessor.transform(
        features
    )

    path = tmp_path / "preprocessor.joblib"

    save_ann_preprocessor(
        fitted_preprocessor,
        path,
    )

    restored = load_ann_preprocessor(path)

    actual = restored.transform(features)

    np.testing.assert_array_equal(
        expected,
        actual,
    )


def test_unfitted_preprocessor_rejected(
    tmp_path,
) -> None:

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
        ]
    )

    with pytest.raises(NotFittedError):

        save_ann_preprocessor(
            pipeline,
            tmp_path / "preprocessor.joblib",
        )


def test_invalid_preprocessor_type(
    tmp_path,
) -> None:

    with pytest.raises(TypeError):

        save_ann_preprocessor(
            {},
            tmp_path / "preprocessor.joblib",
        )


def test_invalid_loaded_preprocessor(
    tmp_path,
) -> None:

    path = tmp_path / "preprocessor.joblib"

    joblib.dump({}, path)

    with pytest.raises(TypeError):

        load_ann_preprocessor(path)


def test_unfitted_loaded_preprocessor(
    tmp_path,
) -> None:

    path = tmp_path / "preprocessor.joblib"

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
        ]
    )

    joblib.dump(pipeline, path)

    with pytest.raises(NotFittedError):

        load_ann_preprocessor(path)


def test_missing_model_file(
    tmp_path,
) -> None:

    with pytest.raises(FileNotFoundError):

        load_ann_model(
            tmp_path / "missing.pt",
            5,
        )


def test_missing_preprocessor_file(
    tmp_path,
) -> None:

    with pytest.raises(FileNotFoundError):

        load_ann_preprocessor(
            tmp_path / "missing.joblib"
        )

