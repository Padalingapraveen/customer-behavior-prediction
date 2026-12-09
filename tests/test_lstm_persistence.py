
"""Unit tests for LSTM artifact persistence."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.exceptions import NotFittedError

from src.models.lstm_model import build_lstm
from src.models.lstm_persistence import (
    get_lstm_paths,
    load_lstm_model,
    load_lstm_preprocessor,
    save_lstm_model,
    save_lstm_preprocessor,
    validate_lstm_preprocessor,
)
from src.models.lstm_preprocessing import LSTMPreprocessor


@pytest.fixture
def sequences() -> dict[int, pd.DataFrame]:
    """Create deterministic historical purchase sequences."""

    return {
        1001: pd.DataFrame({
            "customer_id": [1001, 1001],
            "purchase_amount": [100.0, 150.0],
            "purchase_gap_days": [0.0, 10.0],
            "days_before_cutoff": [30.0, 20.0],
            "category": ["home_decor", "seasonal"],
        }),
        1002: pd.DataFrame({
            "customer_id": [1002, 1002],
            "purchase_amount": [200.0, 300.0],
            "purchase_gap_days": [0.0, 15.0],
            "days_before_cutoff": [25.0, 10.0],
            "category": ["other", "kitchen_dining"],
        }),
    }


@pytest.fixture
def preprocessor(sequences):
    """Create a fitted LSTM preprocessor."""

    processor = LSTMPreprocessor()
    processor.fit_transform(sequences)

    return processor


@pytest.fixture
def model():
    """Create an evaluation-mode LSTM."""

    torch.manual_seed(42)

    return build_lstm(11).eval()


def test_artifact_paths(tmp_path):
    paths = get_lstm_paths(tmp_path)

    assert len(paths) == 6
    assert len(set(paths.values())) == 6

    assert paths["model"].name == "lstm_purchase_timing.pt"
    assert paths["preprocessor"].suffix == ".joblib"
    assert paths["metadata"].suffix == ".json"
    assert paths["experiment_log"].suffix == ".csv"
    assert paths["training_history"].suffix == ".csv"
    assert paths["learning_curves"].suffix == ".png"

    assert all(
        path.parent == tmp_path
        for path in paths.values()
    )


def test_default_artifact_paths():
    paths = get_lstm_paths()

    assert paths["model"].parent.name == "lstm"
    assert paths["model"].parent.parent.name == "models_artifacts"


def test_model_roundtrip(model, tmp_path):
    path = tmp_path / "model.pt"

    assert save_lstm_model(model, path, 11) == path

    restored = load_lstm_model(path, 11)

    assert path.is_file()
    assert path.stat().st_size > 0
    assert not restored.training

    for name, value in model.state_dict().items():
        assert torch.equal(
            value,
            restored.state_dict()[name],
        )


def test_exact_prediction_reproduction(model, tmp_path):
    features = torch.rand(3, 5, 11)
    lengths = torch.tensor([5, 2, 4])

    path = tmp_path / "model.pt"

    with torch.no_grad():
        expected = model(features, lengths)

    save_lstm_model(model, path, 11)

    restored = load_lstm_model(path, 11)

    with torch.no_grad():
        actual = restored(features, lengths)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
    )


def test_model_save_does_not_change_weights(model, tmp_path):
    before = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    save_lstm_model(
        model,
        tmp_path / "model.pt",
        11,
    )

    for name, value in model.state_dict().items():
        assert torch.equal(before[name], value)


def test_model_save_preserves_training_mode(model, tmp_path):
    model.train()

    save_lstm_model(
        model,
        tmp_path / "model.pt",
        11,
    )

    assert model.training


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_lstm_model(
            tmp_path / "missing.pt",
            11,
        )


def test_invalid_model_suffix(model, tmp_path):
    with pytest.raises(ValueError):
        save_lstm_model(
            model,
            tmp_path / "model.pkl",
            11,
        )


@pytest.mark.parametrize("dimension", [0, -1, True, 1.5])
def test_invalid_input_dimension(model, tmp_path, dimension):
    with pytest.raises(ValueError):
        save_lstm_model(
            model,
            tmp_path / "model.pt",
            dimension,
        )


def test_model_dimension_mismatch(model, tmp_path):
    with pytest.raises(ValueError):
        save_lstm_model(
            model,
            tmp_path / "model.pt",
            12,
        )


def test_invalid_model_type(tmp_path):
    with pytest.raises(TypeError):
        save_lstm_model(
            torch.nn.Linear(11, 1),
            tmp_path / "model.pt",
            11,
        )


def test_incompatible_saved_architecture(model, tmp_path):
    path = tmp_path / "model.pt"

    save_lstm_model(model, path, 11)

    with pytest.raises(RuntimeError):
        load_lstm_model(path, 12)


def test_nonfinite_model_weights(model, tmp_path):
    path = tmp_path / "model.pt"

    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))

    with pytest.raises(FloatingPointError):
        save_lstm_model(model, path, 11)

    assert not path.exists()


def test_empty_saved_state(tmp_path):
    path = tmp_path / "model.pt"

    torch.save({}, path)

    with pytest.raises(ValueError):
        load_lstm_model(path, 11)


def test_invalid_state_entry(tmp_path):
    path = tmp_path / "model.pt"

    torch.save({"invalid": 123}, path)

    with pytest.raises(ValueError):
        load_lstm_model(path, 11)


def test_nonfinite_saved_state(tmp_path):
    path = tmp_path / "model.pt"

    torch.save(
        {"weight": torch.tensor([float("inf")])},
        path,
    )

    with pytest.raises(FloatingPointError):
        load_lstm_model(path, 11)


def test_failed_save_preserves_existing_model(model, tmp_path):
    path = tmp_path / "model.pt"

    save_lstm_model(model, path, 11)

    original = path.read_bytes()

    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))

    with pytest.raises(FloatingPointError):
        save_lstm_model(model, path, 11)

    assert path.read_bytes() == original


def test_preprocessor_roundtrip(preprocessor, tmp_path):
    path = tmp_path / "processor.joblib"

    assert save_lstm_preprocessor(preprocessor, path) == path

    restored = load_lstm_preprocessor(path)

    assert restored.feature_names == preprocessor.feature_names
    assert restored.training_customers_ == 2
    assert restored.training_events_ == 4

    for name in ("mean_", "scale_", "var_"):
        np.testing.assert_array_equal(
            getattr(restored.scaler, name),
            getattr(preprocessor.scaler, name),
        )


def test_transformation_reproduction(
    preprocessor,
    sequences,
    tmp_path,
):
    expected = preprocessor.transform(sequences)

    path = tmp_path / "processor.joblib"

    save_lstm_preprocessor(preprocessor, path)

    restored = load_lstm_preprocessor(path)

    actual = restored.transform(sequences)

    assert actual.keys() == expected.keys()

    for customer_id in expected:
        np.testing.assert_array_equal(
            actual[customer_id],
            expected[customer_id],
        )


def test_unfitted_preprocessor(tmp_path):
    with pytest.raises(NotFittedError):
        save_lstm_preprocessor(
            LSTMPreprocessor(),
            tmp_path / "processor.joblib",
        )


def test_invalid_preprocessor_type(tmp_path):
    with pytest.raises(TypeError):
        save_lstm_preprocessor(
            {},
            tmp_path / "processor.joblib",
        )


def test_invalid_serialized_preprocessor(tmp_path):
    path = tmp_path / "processor.joblib"

    joblib.dump({}, path)

    with pytest.raises(TypeError):
        load_lstm_preprocessor(path)


def test_missing_preprocessor(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_lstm_preprocessor(
            tmp_path / "missing.joblib"
        )


def test_invalid_preprocessor_suffix(preprocessor, tmp_path):
    with pytest.raises(ValueError):
        save_lstm_preprocessor(
            preprocessor,
            tmp_path / "processor.pkl",
        )


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("mean_", np.array([np.nan, 0.0, 0.0])),
        ("scale_", np.array([0.0, 1.0, 1.0])),
        ("var_", np.array([-1.0, 1.0, 1.0])),
        ("mean_", np.array([1.0, 2.0])),
    ],
)
def test_invalid_scaler_statistics(
    preprocessor,
    attribute,
    value,
):
    setattr(preprocessor.scaler, attribute, value)

    with pytest.raises(ValueError):
        validate_lstm_preprocessor(preprocessor)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("training_customers_", 0),
        ("training_customers_", True),
        ("training_events_", -1),
        ("training_events_", 1),
        ("training_events_", 100),
    ],
)
def test_invalid_preprocessing_counts(
    preprocessor,
    attribute,
    value,
):
    setattr(preprocessor, attribute, value)

    with pytest.raises(ValueError):
        validate_lstm_preprocessor(preprocessor)


def test_invalid_scaler_dimension(preprocessor):
    preprocessor.scaler.n_features_in_ = 100

    with pytest.raises(ValueError):
        validate_lstm_preprocessor(preprocessor)


def test_directory_destination(model, tmp_path):
    path = tmp_path / "directory.pt"
    path.mkdir()

    with pytest.raises(ValueError):
        save_lstm_model(model, path, 11)


def test_nested_artifact_directory(model, tmp_path):
    path = Path(tmp_path) / "nested" / "model.pt"

    save_lstm_model(model, path, 11)

    assert path.is_file()
