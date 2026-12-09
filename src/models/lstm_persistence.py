
"""Persistence and restoration of trained LSTM models."""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.utils.validation import check_is_fitted

from src.models.ann_persistence import (
    validate_artifact_path,
    validate_input_dim,
    validate_state_dict,
)
from src.models.evaluation_persistence import temporary_destination
from src.models.lstm_model import PurchaseTimingLSTM, build_lstm
from src.models.lstm_preprocessing import LSTMPreprocessor
from src.utils.config import get_project_path, load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


def get_lstm_paths(
    output_directory: Path | None = None,
) -> dict[str, Path]:
    """Resolve configured LSTM artifact destinations."""

    config = load_config()
    settings = config["modeling"]["lstm"]["output"]

    if output_directory is None:
        directory = settings["directory"]

        if (
            not isinstance(directory, str)
            or not directory
            or directory in {".", ".."}
            or any(char in directory for char in "/\\:")
        ):
            raise ValueError("Invalid LSTM output directory.")

        output_directory = (
            get_project_path(config["paths"]["model_artifacts"])
            / directory
        )

    suffixes = {
        "model": ".pt",
        "preprocessor": ".joblib",
        "metadata": ".json",
        "experiment_log": ".csv",
        "training_history": ".csv",
        "learning_curves": ".png",
    }

    paths = {}

    for name, suffix in suffixes.items():
        filename = settings[name]

        if (
            not isinstance(filename, str)
            or not filename
            or any(char in filename for char in "/\\:")
            or Path(filename).suffix != suffix
        ):
            raise ValueError(
                f"Invalid LSTM artifact filename: {name}"
            )

        paths[name] = Path(output_directory) / filename

    if len(set(paths.values())) != len(paths):
        raise ValueError("Duplicate LSTM artifact destinations.")

    return paths


def load_lstm_model(
    path: Path,
    input_dim: int,
) -> PurchaseTimingLSTM:
    """Restore trusted LSTM weights on the CPU."""

    path = validate_artifact_path(
        path, ".pt", must_exist=True
    )

    validate_input_dim(input_dim)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    validate_state_dict(state)

    model = build_lstm(input_dim)
    model.load_state_dict(state, strict=True)
    model.eval()

    logger.info("LSTM model restored: %s", path)

    return model


def save_lstm_model(
    model: PurchaseTimingLSTM,
    path: Path,
    input_dim: int,
) -> Path:
    """Atomically save and verify LSTM model weights."""

    path = validate_artifact_path(path, ".pt")
    validate_input_dim(input_dim)

    if not isinstance(model, PurchaseTimingLSTM):
        raise TypeError("Expected PurchaseTimingLSTM.")

    config = load_config()
    settings = config["modeling"]["lstm"]

    expected = {
        "input_dim": input_dim,
        "hidden_size": settings["hidden_size"],
        "num_layers": settings["num_layers"],
        "horizon": config["features"]["churn_window_days"],
        "max_sequence_length": settings["max_sequence_length"],
    }

    for name, value in expected.items():
        if getattr(model, name) != value:
            raise ValueError(
                f"Model configuration mismatch: {name}"
            )

    if model.dropout.p != settings["dropout"]:
        raise ValueError("Model dropout mismatch.")

    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    validate_state_dict(state)

    with temporary_destination(path) as temporary:
        torch.save(state, temporary)

        restored = load_lstm_model(
            temporary,
            input_dim,
        )

        for name, value in restored.state_dict().items():
            if not torch.equal(state[name], value):
                raise RuntimeError(
                    f"Model state verification failed: {name}"
                )

    logger.info("LSTM model saved: %s", path)

    return path


def validate_lstm_preprocessor(
    preprocessor: LSTMPreprocessor,
) -> None:
    """Validate fitted preprocessing statistics and feature schema."""

    if not isinstance(preprocessor, LSTMPreprocessor):
        raise TypeError("Expected LSTMPreprocessor.")

    check_is_fitted(preprocessor.scaler)

    expected = LSTMPreprocessor()

    for name in (
        "numeric_features",
        "categories",
        "feature_names",
        "max_sequence_length",
        "input_dim",
    ):
        if getattr(preprocessor, name) != getattr(expected, name):
            raise ValueError(
                f"Preprocessor configuration mismatch: {name}"
            )

    feature_count = len(preprocessor.numeric_features)

    if preprocessor.scaler.n_features_in_ != feature_count:
        raise ValueError("Invalid scaler feature count.")

    for name in ("mean_", "scale_", "var_"):
        values = np.asarray(
            getattr(preprocessor.scaler, name),
            dtype=float,
        )

        if (
            values.shape != (feature_count,)
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                f"Invalid scaler statistics: {name}"
            )

        if name == "scale_" and (values <= 0).any():
            raise ValueError("Scaler scales must be positive.")

        if name == "var_" and (values < 0).any():
            raise ValueError("Scaler variances cannot be negative.")

    for name in ("training_customers_", "training_events_"):
        value = getattr(preprocessor, name, None)

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value <= 0
        ):
            raise ValueError(
                f"Invalid preprocessing count: {name}"
            )

    if preprocessor.training_events_ < preprocessor.training_customers_:
        raise ValueError("Invalid training event count.")

    if not np.all(
        preprocessor.scaler.n_samples_seen_
        == preprocessor.training_events_
    ):
        raise ValueError("Scaler training event count mismatch.")


def load_lstm_preprocessor(
    path: Path,
) -> LSTMPreprocessor:
    """Restore a trusted fitted LSTM preprocessor."""

    path = validate_artifact_path(
        path,
        ".joblib",
        must_exist=True,
    )

    preprocessor = joblib.load(path)

    validate_lstm_preprocessor(preprocessor)

    logger.info("LSTM preprocessor restored: %s", path)

    return preprocessor


def save_lstm_preprocessor(
    preprocessor: LSTMPreprocessor,
    path: Path,
) -> Path:
    """Atomically save and verify fitted preprocessing statistics."""

    path = validate_artifact_path(path, ".joblib")

    validate_lstm_preprocessor(preprocessor)

    with temporary_destination(path) as temporary:
        joblib.dump(
            preprocessor,
            temporary,
            compress=3,
        )

        restored = load_lstm_preprocessor(temporary)

        for name in ("mean_", "scale_", "var_"):
            np.testing.assert_array_equal(
                getattr(preprocessor.scaler, name),
                getattr(restored.scaler, name),
            )

        for name in (
            "training_customers_",
            "training_events_",
        ):
            if getattr(preprocessor, name) != getattr(restored, name):
                raise RuntimeError(
                    f"Preprocessor verification failed: {name}"
                )

    logger.info("LSTM preprocessor saved: %s", path)

    return path
