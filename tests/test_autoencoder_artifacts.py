"""Fast synthetic tests for autoencoder artifact components."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.models.autoencoder_dataset import get_autoencoder_features
from src.models.autoencoder_experiment_logger import log_autoencoder_experiment
from src.models.autoencoder_metadata import build_autoencoder_experiment_record, build_autoencoder_metadata
from src.models.autoencoder_model import build_autoencoder
from src.models.autoencoder_persistence import (
    get_autoencoder_paths, load_autoencoder_model, load_autoencoder_preprocessor,
    save_autoencoder_model, save_autoencoder_preprocessor,
)
from src.models.autoencoder_plots import plot_autoencoder_learning_curves, plot_reconstruction_error_distribution
from src.models.autoencoder_preprocessing import AutoencoderPartition, AutoencoderPreparedData, AutoencoderPreprocessor
from src.models.autoencoder_scoring import calibrate_and_score_validation
from src.models.autoencoder_trainer import AutoencoderTrainingResult
from src.models.autoencoder_training import AutoencoderValidationResult, summarize_reconstruction_errors
from src.models.evaluation_persistence import save_evaluation_figure, save_evaluation_json
from src.utils.config import load_config


@pytest.fixture
def sample():
    """Construct small aligned synthetic validation results."""
    names = get_autoencoder_features()
    frame = pd.DataFrame({name: [1., 2., 3.] for name in names})
    frame['customer_id'] = [1, 2, 3]
    frame['prediction_date'] = load_config()['features']['prediction_date']
    prep = AutoencoderPreprocessor().fit(frame)
    model = build_autoencoder(len(names)).eval()
    train = AutoencoderPartition(torch.from_numpy(prep.transform(frame)), (1, 2, 3))
    ids = tuple(range(10, 50))
    validation = AutoencoderPartition(torch.zeros((40, len(names))), ids)
    errors = np.linspace(.1, 2., 40)
    result = AutoencoderValidationResult(float(errors.mean()), ids, errors, np.repeat(errors[:, None], len(names), axis=1), summarize_reconstruction_errors(errors))
    history = pd.DataFrame({'epoch': [1, 2], 'training_loss': [2., 1.], 'validation_loss': [2., result.loss], 'best_validation_loss': [2., result.loss], 'patience_counter': [0, 0]})
    trained = AutoencoderTrainingResult(model, history, result, 2, result.loss, 2, False, .1)
    return frame, AutoencoderPreparedData(train, validation, prep, 1), trained, calibrate_and_score_validation(result)


def test_paths(tmp_path):
    assert len(get_autoencoder_paths(tmp_path)) == 8


def test_model_roundtrip(tmp_path, sample):
    _, data, result, _ = sample
    path = tmp_path / 'model.pt'
    save_autoencoder_model(result.model, path, data.preprocessor.input_dim)
    restored = load_autoencoder_model(path, data.preprocessor.input_dim)
    assert not restored.training
    with torch.inference_mode():
        torch.testing.assert_close(restored(data.train.features), result.model(data.train.features), rtol=0, atol=0)


def test_preprocessor_roundtrip(tmp_path, sample):
    frame, data, _, _ = sample
    path = tmp_path / 'prep.joblib'
    save_autoencoder_preprocessor(data.preprocessor, path)
    np.testing.assert_array_equal(load_autoencoder_preprocessor(path).transform(frame), data.preprocessor.transform(frame))


def test_metadata_and_log(tmp_path, sample):
    _, data, result, scoring = sample
    paths = get_autoencoder_paths(tmp_path)
    metadata = build_autoencoder_metadata(result, scoring, data, paths, 'synthetic-1')
    assert metadata['independent_test_evaluated'] is False
    save_evaluation_json(metadata, paths['metadata'])
    record = build_autoencoder_experiment_record(metadata)
    log_autoencoder_experiment(record, paths['experiment_log'])
    with pytest.raises(ValueError):
        log_autoencoder_experiment(record, paths['experiment_log'])
    log_autoencoder_experiment({**record, 'experiment_id': 'synthetic-2'}, paths['experiment_log'])
    assert len(pd.read_csv(paths['experiment_log'])) == 2


def test_plots(tmp_path, sample):
    _, _, result, scoring = sample
    save_evaluation_figure(plot_autoencoder_learning_curves(result.history, result.best_epoch), tmp_path / 'learning.png')
    save_evaluation_figure(plot_reconstruction_error_distribution(scoring), tmp_path / 'errors.png')


def test_bad_history(sample):
    _, _, result, _ = sample
    with pytest.raises(ValueError):
        plot_autoencoder_learning_curves(result.history, 1)


def test_bad_metadata(tmp_path, sample):
    _, data, result, scoring = sample
    result.best_score += 1
    with pytest.raises(ValueError):
        build_autoencoder_metadata(result, scoring, data, get_autoencoder_paths(tmp_path))
