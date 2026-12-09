
"""Persistence and restoration of trained ANN models."""

from pathlib import Path

import joblib
import torch

from sklearn.pipeline import Pipeline
from torch import nn

from src.models.ann_model import build_ann

from src.models.evaluation_persistence import (
    temporary_destination,
)

from src.utils.config import (
    get_project_path,
    load_config,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_ann_paths(
    output_directory: Path | None = None,
) -> dict[str, Path]:
    """Resolve configured ANN artifact destinations."""

    config = load_config()

    settings = config["modeling"]["ann"]["output"]

    if output_directory is None:

        root = get_project_path(
            config["paths"]["model_artifacts"]
        )

        directory = settings["directory"]

        if (
            not isinstance(directory, str)
            or not directory
            or directory in {".", ".."}
            or "/" in directory
            or "\\" in directory
            or ":" in directory
        ):
            raise ValueError(
                "Invalid ANN output directory"
            )

        output_directory = root / directory

    output_directory = Path(output_directory)

    expected_suffixes = {
        "model": ".pt",
        "preprocessor": ".joblib",
        "metadata": ".json",
        "experiment_log": ".csv",
        "training_history": ".csv",
        "learning_curves": ".png",
        "model_comparison": ".csv",
        "selection_metadata": ".json",
    }

    paths = {}

    for name, suffix in expected_suffixes.items():

        filename = settings[name]

        if (
            not isinstance(filename, str)
            or not filename
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or Path(filename).suffix != suffix
        ):
            raise ValueError(
                f"Invalid ANN artifact filename: {name}"
            )

        paths[name] = (
            output_directory / filename
        )

    if len(set(paths.values())) != len(paths):

        raise ValueError(
            "Duplicate ANN artifact destinations"
        )

    return paths


def validate_artifact_path(
    path: Path,
    suffix: str,
    must_exist: bool = False,
) -> Path:
    """Validate an ANN artifact destination or source."""

    path = Path(path)

    if path.suffix != suffix:

        raise ValueError(
            f"Artifact must have suffix {suffix}"
        )

    if path.is_symlink():

        raise ValueError(
            "Symbolic-link artifacts are not supported"
        )

    if path.exists() and not path.is_file():

        raise ValueError(
            "Artifact path must refer to a file"
        )

    if must_exist and not path.is_file():

        raise FileNotFoundError(path)

    return path


def validate_input_dim(
    input_dim: int,
) -> None:
    """Validate the ANN input feature count."""

    if (
        isinstance(input_dim, bool)
        or not isinstance(input_dim, int)
        or input_dim <= 0
    ):
        raise ValueError(
            "Input dimension must be a positive integer"
        )


def validate_state_dict(
    state: dict[str, torch.Tensor],
) -> None:
    """Reject invalid or non-finite model parameters."""

    if not isinstance(state, dict) or not state:

        raise ValueError(
            "Model state cannot be empty"
        )

    for name, value in state.items():

        if (
            not isinstance(name, str)
            or not isinstance(value, torch.Tensor)
        ):
            raise ValueError(
                "Invalid model state entry"
            )

        if not torch.isfinite(value).all():

            raise FloatingPointError(
                f"Non-finite model state: {name}"
            )


def load_ann_model(
    path: Path,
    input_dim: int,
) -> nn.Module:
    """Restore trusted ANN weights using the configured architecture."""

    path = validate_artifact_path(
        path,
        suffix=".pt",
        must_exist=True,
    )

    validate_input_dim(input_dim)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    validate_state_dict(state)

    model = build_ann(input_dim)

    model.load_state_dict(
        state,
        strict=True,
    )

    model.eval()

    logger.info(
        "ANN model restored: %s",
        path,
    )

    return model


def save_ann_model(
    model: nn.Module,
    path: Path,
    input_dim: int,
) -> Path:
    """Atomically save and verify ANN model weights."""

    path = validate_artifact_path(
        path,
        suffix=".pt",
    )

    validate_input_dim(input_dim)

    state = {
        name: value.detach().cpu().clone()
        for name, value
        in model.state_dict().items()
    }

    validate_state_dict(state)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with temporary_destination(path) as temporary:

        torch.save(
            state,
            temporary,
        )

        # Verify the serialized weights before replacing
        # the final artifact.

        restored_state = torch.load(
            temporary,
            map_location="cpu",
            weights_only=True,
        )

        validate_state_dict(restored_state)

        restored = build_ann(input_dim)

        restored.load_state_dict(
            restored_state,
            strict=True,
        )

        for name, value in restored.state_dict().items():

            if not torch.equal(
                state[name],
                value,
            ):
                raise RuntimeError(
                    f"Model state verification failed: {name}"
                )

    logger.info(
        "ANN model saved: %s",
        path,
    )

    return path


def load_ann_preprocessor(
    path: Path,
) -> Pipeline:
    """Load a trusted fitted preprocessing pipeline."""

    path = validate_artifact_path(
        path,
        suffix=".joblib",
        must_exist=True,
    )

    preprocessor = joblib.load(path)

    if not isinstance(preprocessor, Pipeline):

        raise TypeError(
            "Artifact is not a preprocessing pipeline"
        )

    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(preprocessor)

    logger.info(
        "ANN preprocessor restored: %s",
        path,
    )

    return preprocessor


def save_ann_preprocessor(
    preprocessor: Pipeline,
    path: Path,
) -> Path:
    """Atomically save a fitted preprocessing pipeline."""

    from sklearn.utils.validation import check_is_fitted

    path = validate_artifact_path(
        path,
        suffix=".joblib",
    )

    if not isinstance(preprocessor, Pipeline):

        raise TypeError(
            "Expected a scikit-learn Pipeline"
        )

    check_is_fitted(preprocessor)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with temporary_destination(path) as temporary:

        joblib.dump(
            preprocessor,
            temporary,
            compress=3,
        )

        restored = joblib.load(temporary)

        if not isinstance(restored, Pipeline):

            raise TypeError(
                "Restored preprocessor has invalid type"
            )

        check_is_fitted(restored)

    logger.info(
        "ANN preprocessor saved: %s",
        path,
    )

    return path
