"""Persist trusted autoencoder weights and fitted preprocessing."""
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.utils.validation import check_is_fitted

from src.models.ann_persistence import validate_artifact_path, validate_state_dict
from src.models.autoencoder_model import CustomerAutoencoder, build_autoencoder
from src.models.autoencoder_preprocessing import AutoencoderPreprocessor
from src.models.evaluation_persistence import temporary_destination
from src.utils.config import get_project_path, load_config

SUFFIXES = {
    "model": ".pt", "preprocessor": ".joblib", "metadata": ".json",
    "experiment_log": ".csv", "training_history": ".csv",
    "learning_curves": ".png", "anomaly_scores": ".csv",
    "error_distribution": ".png",
}


def get_autoencoder_paths(output_directory: Path | None = None) -> dict[str, Path]:
    """Resolve all eight configured artifact paths."""
    config = load_config()
    output = config["modeling"]["autoencoder"]["output"]
    directory = output["directory"]
    if not isinstance(directory, str) or not directory or directory in {".", ".."} or any(c in directory for c in "/\\:"):
        raise ValueError("Invalid output directory.")
    root = Path(output_directory) if output_directory is not None else get_project_path(config["paths"]["model_artifacts"]) / directory
    paths = {}
    for key, suffix in SUFFIXES.items():
        name = output[key]
        if not isinstance(name, str) or any(c in name for c in "/\\:") or Path(name).suffix != suffix:
            raise ValueError(f"Invalid artifact filename: {key}")
        paths[key] = root / name
    if len({str(p).casefold() for p in paths.values()}) != len(paths):
        raise ValueError("Duplicate artifact destinations.")
    return paths


def load_autoencoder_model(path: Path, input_dim: int) -> CustomerAutoencoder:
    """Restore weights on CPU in evaluation mode."""
    path = validate_artifact_path(path, ".pt", must_exist=True)
    state = torch.load(path, map_location="cpu", weights_only=True)
    validate_state_dict(state)
    model = build_autoencoder(input_dim)
    model.load_state_dict(state, strict=True)
    return model.eval()


def save_autoencoder_model(model: CustomerAutoencoder, path: Path, input_dim: int) -> Path:
    """Save weights atomically and verify exact restoration."""
    path = validate_artifact_path(path, ".pt")
    if not isinstance(model, CustomerAutoencoder):
        raise TypeError("Expected CustomerAutoencoder.")
    settings = load_config()["modeling"]["autoencoder"]
    if (model.input_dim, model.hidden_dim, model.latent_dim) != (input_dim, settings["hidden_dim"], settings["latent_dim"]):
        raise ValueError("Model architecture mismatch.")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    validate_state_dict(state)
    with temporary_destination(path) as temporary:
        torch.save(state, temporary)
        restored = load_autoencoder_model(temporary, input_dim)
        if any(not torch.equal(v, restored.state_dict()[k]) for k, v in state.items()):
            raise RuntimeError("Model restoration mismatch.")
    return path


def validate_autoencoder_preprocessor(preprocessor: AutoencoderPreprocessor) -> None:
    """Check fitted scaler statistics and configured feature order."""
    if not isinstance(preprocessor, AutoencoderPreprocessor):
        raise TypeError("Expected AutoencoderPreprocessor.")
    check_is_fitted(preprocessor, ["training_customers_", "feature_names_"])
    check_is_fitted(preprocessor.scaler)
    expected = AutoencoderPreprocessor()
    if preprocessor.feature_names != expected.feature_names or preprocessor.feature_names_ != expected.feature_names or preprocessor.log_features != expected.log_features:
        raise ValueError("Preprocessor feature mismatch.")
    scaler = preprocessor.scaler
    count = preprocessor.training_customers_
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("Invalid training count.")
    if scaler.n_features_in_ != expected.input_dim or not np.all(scaler.n_samples_seen_ == count) or not scaler.with_mean or not scaler.with_std:
        raise ValueError("Invalid scaler configuration.")
    for name in ("mean_", "scale_", "var_"):
        values = np.asarray(getattr(scaler, name))
        if values.shape != (expected.input_dim,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid scaler statistics: {name}")
        if (name == "scale_" and (values <= 0).any()) or (name == "var_" and (values < 0).any()):
            raise ValueError(f"Invalid scaler statistics: {name}")


def load_autoencoder_preprocessor(path: Path) -> AutoencoderPreprocessor:
    """Load a trusted local joblib artifact only."""
    value = joblib.load(validate_artifact_path(path, ".joblib", must_exist=True))
    validate_autoencoder_preprocessor(value)
    return value


def save_autoencoder_preprocessor(preprocessor: AutoencoderPreprocessor, path: Path) -> Path:
    """Save fitted preprocessing with read-back verification."""
    path = validate_artifact_path(path, ".joblib")
    validate_autoencoder_preprocessor(preprocessor)
    with temporary_destination(path) as temporary:
        joblib.dump(preprocessor, temporary, compress=3)
        restored = load_autoencoder_preprocessor(temporary)
        for name in ("mean_", "scale_", "var_"):
            np.testing.assert_array_equal(getattr(preprocessor.scaler, name), getattr(restored.scaler, name))
        if restored.training_customers_ != preprocessor.training_customers_:
            raise RuntimeError("Training count mismatch.")
    return path
