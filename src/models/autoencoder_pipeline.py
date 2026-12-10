"""Train, verify and publish validation-only autoencoder artifacts."""
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.autoencoder_batching import build_autoencoder_loader
from src.models.autoencoder_dataset import load_autoencoder_raw_data
from src.models.autoencoder_experiment_logger import EXPERIMENT_COLUMNS, log_autoencoder_experiment
from src.models.autoencoder_metadata import build_autoencoder_experiment_record, build_autoencoder_metadata
from src.models.autoencoder_model import build_autoencoder, configure_autoencoder_runtime
from src.models.autoencoder_persistence import (
    SUFFIXES, get_autoencoder_paths, load_autoencoder_model, load_autoencoder_preprocessor,
    save_autoencoder_model, save_autoencoder_preprocessor,
)
from src.models.autoencoder_plots import plot_autoencoder_learning_curves, plot_reconstruction_error_distribution
from src.models.autoencoder_preprocessing import build_autoencoder_partition, prepare_autoencoder_partitions
from src.models.autoencoder_scoring import calibrate_and_score_validation
from src.models.autoencoder_trainer import fit_autoencoder
from src.models.autoencoder_training import build_loss_function, evaluate_autoencoder
from src.models.evaluation_persistence import save_evaluation_csv, save_evaluation_figure, save_evaluation_json
from src.models.evaluation_pipeline import calculate_file_hashes, verify_file_integrity
from src.utils.config import get_project_path, load_config

logger = logging.getLogger(__name__)
REQUIRED_ARTIFACTS = tuple(SUFFIXES)


def get_protected_paths() -> list[Path]:
    """Protect existing processed datasets and historical model artifacts."""
    config = load_config()
    processed = get_project_path(config['paths']['processed_data'])
    artifacts = get_project_path(config['paths']['model_artifacts'])
    required = [processed / config['features']['output']['advanced_customer_features'],
                processed / config['modeling']['output']['split_manifest']]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    return sorted({p.resolve() for root in (processed, artifacts) for p in root.rglob('*') if p.is_file()})


def validate_output_paths(paths: dict[str, Path]) -> None:
    """Reject invalid, duplicate or existing destinations."""
    if set(paths) != set(SUFFIXES):
        raise ValueError('Invalid artifact schema.')
    for key, path in paths.items():
        if path.suffix != SUFFIXES[key] or path.is_symlink():
            raise ValueError(f'Invalid destination: {path}')
        if path.exists():
            raise FileExistsError(path)
        if any(p.is_symlink() or (p.exists() and not p.is_dir()) for p in path.parents):
            raise ValueError(f'Invalid parent: {path}')
    resolved = {p.resolve() for p in paths.values()}
    if len(resolved) != len(paths) or len({p.parent for p in resolved}) != 1:
        raise ValueError('Artifacts require distinct paths in one directory.')


def verify_artifacts(paths: dict[str, Path]) -> None:
    """Check all required files and PNG signatures."""
    if set(paths) != set(SUFFIXES):
        raise ValueError('Invalid artifact schema.')
    for key, path in paths.items():
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f'Invalid artifact: {key}')
        if SUFFIXES[key] == '.png':
            with path.open('rb') as stream:
                if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                    raise RuntimeError(f'Invalid PNG: {key}')


def publish_artifacts(staged: dict[str, Path], output: dict[str, Path], protected: dict[Path, str]) -> None:
    """Publish exclusively and roll back newly created files on failure."""
    verify_artifacts(staged)
    validate_output_paths(output)
    hashes = calculate_file_hashes(list(staged.values()))
    published = []
    try:
        for key in REQUIRED_ARTIFACTS:
            output[key].parent.mkdir(parents=True, exist_ok=True)
            os.link(staged[key], output[key])
            published.append(output[key])
        verify_artifacts(output)
        actual = calculate_file_hashes(list(output.values()))
        if any(hashes[staged[k]] != actual[output[k]] for k in REQUIRED_ARTIFACTS):
            raise RuntimeError('Published artifact hash mismatch.')
        verify_file_integrity(protected)
    except BaseException:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise


def verify_csv(path: Path, expected: pd.DataFrame) -> None:
    """Verify CSV round-trip values and ordering."""
    strings = {c: str for c in expected if pd.api.types.is_object_dtype(expected[c]) or pd.api.types.is_string_dtype(expected[c])}
    restored = pd.read_csv(path, dtype=strings, keep_default_na=False, float_precision='round_trip')
    pd.testing.assert_frame_equal(restored, expected.reset_index(drop=True), check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-10)


def run_autoencoder_pipeline(output_directory: Path | None = None) -> dict[str, Any]:
    """Execute one official training run with validation-only scoring."""
    output = get_autoencoder_paths(output_directory)
    validate_output_paths(output)
    protected = calculate_file_hashes(get_protected_paths())
    try:
        seed = load_config()['project']['random_seed']
        device = configure_autoencoder_runtime(seed)
        raw = load_autoencoder_raw_data()
        data = prepare_autoencoder_partitions(raw)
        train = build_autoencoder_loader(data.train, training=True, seed=seed)
        validation = build_autoencoder_loader(data.validation, training=False, seed=seed)
        dim = data.preprocessor.input_dim
        result = fit_autoencoder(build_autoencoder(dim), train, validation, device)
        scoring = calibrate_and_score_validation(result.validation)
        metadata = build_autoencoder_metadata(result, scoring, data, output)
        record = build_autoencoder_experiment_record(metadata)
        parent = output['model'].parent
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.autoencoder_staging_', dir=parent) as directory:
            staged = get_autoencoder_paths(Path(directory))
            save_autoencoder_model(result.model, staged['model'], dim)
            save_autoencoder_preprocessor(data.preprocessor, staged['preprocessor'])
            save_evaluation_json(metadata, staged['metadata'])
            log_autoencoder_experiment(record, staged['experiment_log'])
            save_evaluation_csv(result.history, staged['training_history'])
            save_evaluation_csv(scoring.scores, staged['anomaly_scores'])
            for key, figure in [('learning_curves', plot_autoencoder_learning_curves(result.history, result.best_epoch)), ('error_distribution', plot_reconstruction_error_distribution(scoring))]:
                try:
                    save_evaluation_figure(figure, staged[key])
                finally:
                    figure.clear()
            if json.loads(staged['metadata'].read_text(encoding='utf-8')) != metadata:
                raise RuntimeError('Metadata mismatch.')
            verify_csv(staged['training_history'], result.history)
            verify_csv(staged['anomaly_scores'], scoring.scores)
            verify_csv(staged['experiment_log'], pd.DataFrame([record], columns=EXPERIMENT_COLUMNS))
            prep = load_autoencoder_preprocessor(staged['preprocessor'])
            for name in ('mean_', 'scale_', 'var_'):
                np.testing.assert_array_equal(getattr(prep.scaler, name), getattr(data.preprocessor.scaler, name))
            partition = build_autoencoder_partition(raw.validation, prep)
            if partition.customer_ids != data.validation.customer_ids:
                raise RuntimeError('Restored customer alignment mismatch.')
            torch.testing.assert_close(partition.features, data.validation.features, rtol=0, atol=0)
            model = load_autoencoder_model(staged['model'], dim).to(device)
            restored = evaluate_autoencoder(model, build_autoencoder_loader(partition, training=False, seed=seed), build_loss_function(), device)
            if restored.customer_ids != result.validation.customer_ids:
                raise RuntimeError('Restored validation IDs mismatch.')
            np.testing.assert_array_equal(restored.reconstruction_errors, result.validation.reconstruction_errors)
            np.testing.assert_array_equal(restored.feature_errors, result.validation.feature_errors)
            np.testing.assert_allclose(restored.loss, result.validation.loss, rtol=1e-7, atol=1e-8)
            pd.testing.assert_frame_equal(calibrate_and_score_validation(restored).scores, scoring.scores)
            verify_file_integrity(protected)
            publish_artifacts(staged, output, protected)
        logger.info('Official autoencoder published: %d artifacts', len(output))
        return metadata
    finally:
        verify_file_integrity(protected)


def main() -> None:
    """Run official training and print verified metadata."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    metadata = run_autoencoder_pipeline()
    print(json.dumps(metadata, indent=2, allow_nan=False))
    for key, path in get_autoencoder_paths().items():
        print(f'{key}: {path.name} | {path.stat().st_size:,} bytes')
    print('STEP 334 OFFICIAL TRAINING COMPLETED')


if __name__ == '__main__':
    main()
