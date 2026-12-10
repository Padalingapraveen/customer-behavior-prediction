"""Fast integration tests for official autoencoder publication."""
import pandas as pd
import pytest

from src.models import autoencoder_pipeline as pipeline
from src.models.autoencoder_dataset import AutoencoderRawData, get_autoencoder_features
from src.utils.config import load_config


@pytest.fixture
def paths(tmp_path):
    return pipeline.get_autoencoder_paths(tmp_path / 'official')


@pytest.fixture
def staged(tmp_path):
    paths = pipeline.get_autoencoder_paths(tmp_path / 'stage')
    for key, path in paths.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'\x89PNG\r\n\x1a\nsynthetic' if pipeline.SUFFIXES[key] == '.png' else b'synthetic')
    return paths


def test_existing_output(paths):
    paths['model'].parent.mkdir()
    paths['model'].write_bytes(b'original')
    with pytest.raises(FileExistsError):
        pipeline.run_autoencoder_pipeline(paths['model'].parent)
    assert paths['model'].read_bytes() == b'original'


def test_publication(staged, paths):
    pipeline.publish_artifacts(staged, paths, {})
    assert all(paths[k].read_bytes() == staged[k].read_bytes() for k in paths)


@pytest.mark.parametrize('key', pipeline.REQUIRED_ARTIFACTS)
def test_rollback(staged, paths, key, monkeypatch):
    original = pipeline.os.link

    def fail(source, destination):
        if destination == paths[key]:
            raise OSError('simulated')
        original(source, destination)

    monkeypatch.setattr(pipeline.os, 'link', fail)
    with pytest.raises(OSError):
        pipeline.publish_artifacts(staged, paths, {})
    assert not any(p.exists() for p in paths.values())


def test_invalid_stage(staged, paths):
    staged['error_distribution'].write_bytes(b'invalid')
    with pytest.raises(RuntimeError):
        pipeline.publish_artifacts(staged, paths, {})
    assert not any(p.exists() for p in paths.values())


def test_complete_pipeline(tmp_path, monkeypatch):
    def frame(start, count):
        result = pd.DataFrame({name: [float(i + 1) for i in range(count)] for name in get_autoencoder_features()})
        result['customer_id'] = range(start, start + count)
        result['prediction_date'] = load_config()['features']['prediction_date']
        return result

    raw = AutoencoderRawData(frame(1, 64), frame(100, 40), 10)
    protected = tmp_path / 'historical.csv'
    protected.write_bytes(b'original')
    monkeypatch.setattr(pipeline, 'get_protected_paths', lambda: [protected])
    monkeypatch.setattr(pipeline, 'load_autoencoder_raw_data', lambda: raw)
    original_fit = pipeline.fit_autoencoder

    def fast_fit(*args, **kwargs):
        return original_fit(*args, **kwargs, max_epochs=2)

    monkeypatch.setattr(pipeline, 'fit_autoencoder', fast_fit)
    output = tmp_path / 'official'
    metadata = pipeline.run_autoencoder_pipeline(output)
    assert metadata['independent_test_evaluated'] is False
    assert metadata['training']['epochs_completed'] == 2
    paths = pipeline.get_autoencoder_paths(output)
    pipeline.verify_artifacts(paths)
    assert len(pd.read_csv(paths['anomaly_scores'])) == 40
    assert protected.read_bytes() == b'original'
