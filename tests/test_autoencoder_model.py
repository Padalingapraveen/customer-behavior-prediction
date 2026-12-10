"""Tests for the customer behavior autoencoder architecture."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from src.models import autoencoder_model as module
from src.models.autoencoder_model import (
    CustomerAutoencoder,
    build_autoencoder,
    configure_autoencoder_runtime,
    count_trainable_parameters,
    validate_dimensions,
)
from src.utils.config import load_config


@pytest.fixture
def model() -> CustomerAutoencoder:
    """Create a configured autoencoder."""

    configure_autoencoder_runtime()

    return build_autoencoder(8)


@pytest.fixture
def features() -> torch.Tensor:
    """Create synthetic standardized customer features."""

    generator = torch.Generator().manual_seed(42)

    return torch.randn(
        16,
        8,
        generator=generator,
        dtype=torch.float32,
    )


def test_valid_dimensions():
    validate_dimensions(8, 6, 3)


@pytest.mark.parametrize(
    "dimensions",
    [
        (0, 6, 3),
        (-8, 6, 3),
        (True, 6, 3),
        (8.0, 6, 3),
        ("8", 6, 3),
        (8, 0, 3),
        (8, -6, 3),
        (8, True, 3),
        (8, 6.0, 3),
        (8, 6, 0),
        (8, 6, -3),
        (8, 6, True),
        (8, 6, 3.0),
        (8, 8, 3),
        (8, 9, 3),
        (8, 6, 6),
        (8, 6, 7),
    ],
)
def test_invalid_dimensions(dimensions):
    with pytest.raises(ValueError):
        validate_dimensions(*dimensions)


def test_model_type(model):
    assert isinstance(model, nn.Module)

    assert isinstance(
        model,
        CustomerAutoencoder,
    )


def test_configured_dimensions(model):
    assert model.input_dim == 8

    assert model.hidden_dim == 6

    assert model.latent_dim == 3


def test_encoder_architecture(model):
    assert isinstance(
        model.encoder[0],
        nn.Linear,
    )

    assert model.encoder[0].in_features == 8

    assert model.encoder[0].out_features == 6

    assert isinstance(
        model.encoder[1],
        nn.ReLU,
    )

    assert isinstance(
        model.encoder[2],
        nn.Linear,
    )

    assert model.encoder[2].in_features == 6

    assert model.encoder[2].out_features == 3


def test_decoder_architecture(model):
    assert isinstance(
        model.decoder[0],
        nn.Linear,
    )

    assert model.decoder[0].in_features == 3

    assert model.decoder[0].out_features == 6

    assert isinstance(
        model.decoder[1],
        nn.ReLU,
    )

    assert isinstance(
        model.decoder[2],
        nn.Linear,
    )

    assert model.decoder[2].in_features == 6

    assert model.decoder[2].out_features == 8


def test_trainable_parameters(model):
    assert count_trainable_parameters(model) == 155


def test_encoder_parameters(model):
    assert count_trainable_parameters(
        model.encoder
    ) == 75


def test_decoder_parameters(model):
    assert count_trainable_parameters(
        model.decoder
    ) == 80


def test_frozen_parameters_excluded(model):
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)

    assert count_trainable_parameters(model) == 80


def test_model_cpu(model):
    assert all(
        parameter.device.type == "cpu"
        for parameter in model.parameters()
    )


def test_model_float32(model):
    assert all(
        parameter.dtype == torch.float32
        for parameter in model.parameters()
    )


def test_encoder_shape(model, features):
    latent = model.encode(features)

    assert latent.shape == (16, 3)


def test_decoder_shape(model, features):
    latent = model.encode(features)

    output = model.decode(latent)

    assert output.shape == (16, 8)


def test_forward_shape(model, features):
    output = model(features)

    assert output.shape == features.shape


def test_forward_dtype(model, features):
    output = model(features)

    assert output.dtype == torch.float32


def test_forward_finite(model, features):
    output = model(features)

    assert torch.isfinite(output).all().item()


def test_latent_finite(model, features):
    latent = model.encode(features)

    assert torch.isfinite(latent).all().item()


def test_forward_matches_encode_decode(
    model,
    features,
):
    direct = model(features)

    separate = model.decode(
        model.encode(features)
    )

    assert torch.equal(direct, separate)


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 16, 32, 64, 128],
)
def test_variable_batch_sizes(model, batch_size):
    features = torch.randn(batch_size, 8)

    output = model(features)

    assert output.shape == (batch_size, 8)


def test_negative_output_supported(model, features):
    with torch.no_grad():
        model.decoder[-1].weight.zero_()

        model.decoder[-1].bias.fill_(-2.0)

    output = model(features)

    assert torch.equal(
        output,
        torch.full_like(features, -2.0),
    )


def test_negative_latent_supported(model, features):
    with torch.no_grad():
        model.encoder[-1].weight.zero_()

        model.encoder[-1].bias.fill_(-1.0)

    latent = model.encode(features)

    assert torch.equal(
        latent,
        torch.full((16, 3), -1.0),
    )


def test_zero_input(model):
    features = torch.zeros(10, 8)

    output = model(features)

    assert torch.isfinite(output).all().item()


def test_extreme_finite_input(model):
    features = torch.full((10, 8), 20.0)

    output = model(features)

    assert torch.isfinite(output).all().item()


def test_input_not_modified(model, features):
    original = features.clone()

    model(features)

    assert torch.equal(features, original)


def test_non_tensor_input(model):
    with pytest.raises(TypeError):
        model([[1.0] * 8])


@pytest.mark.parametrize(
    "shape",
    [
        (8,),
        (2, 3, 8),
        (0, 8),
        (4, 7),
        (4, 9),
    ],
)
def test_invalid_input_shape(model, shape):
    with pytest.raises(ValueError):
        model(torch.zeros(shape))


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float64,
        torch.int64,
        torch.bool,
    ],
)
def test_invalid_input_dtype(model, dtype):
    features = torch.zeros(
        (4, 8),
        dtype=dtype,
    )

    with pytest.raises(
        ValueError,
        match="dtype mismatch",
    ):
        model(features)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_input(model, value):
    features = torch.zeros(4, 8)

    features[0, 0] = value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        model(features)


@pytest.mark.parametrize(
    "shape",
    [
        (3,),
        (0, 3),
        (4, 2),
        (4, 4),
    ],
)
def test_invalid_latent_shape(model, shape):
    with pytest.raises(ValueError):
        model.decode(torch.zeros(shape))


def test_non_finite_latent(model):
    latent = torch.zeros(4, 3)

    latent[0, 0] = float("nan")

    with pytest.raises(ValueError):
        model.decode(latent)


def test_encoder_non_finite_output(
    model,
    features,
):
    with torch.no_grad():
        model.encoder[-1].bias.fill_(
            float("inf")
        )

    with pytest.raises(
        ValueError,
        match="Encoder produced non-finite",
    ):
        model.encode(features)


def test_decoder_non_finite_output(model):
    with torch.no_grad():
        model.decoder[-1].bias.fill_(
            float("inf")
        )

    with pytest.raises(
        ValueError,
        match="Decoder produced non-finite",
    ):
        model.decode(torch.zeros(4, 3))


def test_device_mismatch(model):
    features = torch.empty(
        (4, 8),
        device="meta",
    )

    with pytest.raises(
        ValueError,
        match="device mismatch",
    ):
        model(features)


def test_gradient_flow(model, features):
    output = model(features)

    loss = nn.MSELoss()(
        output,
        features,
    )

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all().item()


def test_optimizer_updates_parameters(
    model,
    features,
):
    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    optimizer.zero_grad()

    output = model(features)

    loss = nn.MSELoss()(
        output,
        features,
    )

    loss.backward()

    optimizer.step()

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.parameters(),
        )
    )


def test_synthetic_learning(model, features):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
    )

    criterion = nn.MSELoss()

    with torch.no_grad():
        initial_loss = criterion(
            model(features),
            features,
        ).item()

    for _ in range(30):
        optimizer.zero_grad()

        loss = criterion(
            model(features),
            features,
        )

        loss.backward()

        optimizer.step()

    with torch.no_grad():
        final_loss = criterion(
            model(features),
            features,
        ).item()

    assert final_loss < initial_loss


def test_eval_mode_determinism(model, features):
    model.eval()

    with torch.no_grad():
        first = model(features)

        second = model(features)

    assert torch.equal(first, second)


def test_runtime_cpu():
    device = configure_autoencoder_runtime()

    assert device.type == "cpu"


def test_runtime_deterministic():
    configure_autoencoder_runtime()

    assert torch.are_deterministic_algorithms_enabled()


def test_runtime_thread_count():
    configure_autoencoder_runtime()

    settings = load_config()["modeling"]["autoencoder"]

    assert torch.get_num_threads() == settings["num_threads"]


def test_same_seed_same_weights():
    configure_autoencoder_runtime(seed=42)

    first = build_autoencoder(8)

    configure_autoencoder_runtime(seed=42)

    second = build_autoencoder(8)

    for left, right in zip(
        first.parameters(),
        second.parameters(),
    ):
        assert torch.equal(left, right)


def test_different_seed_different_weights():
    configure_autoencoder_runtime(seed=42)

    first = build_autoencoder(8)

    configure_autoencoder_runtime(seed=43)

    second = build_autoencoder(8)

    assert any(
        not torch.equal(left, right)
        for left, right in zip(
            first.parameters(),
            second.parameters(),
        )
    )


@pytest.mark.parametrize(
    "seed",
    [-1, True, 1.5, "42"],
)
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        configure_autoencoder_runtime(seed=seed)


def test_invalid_input_dimension():
    with pytest.raises(ValueError):
        build_autoencoder(9)


@pytest.mark.parametrize(
    "key,value",
    [
        ("output_activation", "sigmoid"),
        ("loss", "mae"),
        ("hidden_dim", 9),
        ("latent_dim", 7),
    ],
)
def test_invalid_configuration(
    monkeypatch,
    key,
    value,
):
    config = deepcopy(load_config())

    config["modeling"]["autoencoder"][key] = value

    monkeypatch.setattr(
        module,
        "load_config",
        lambda: config,
    )

    with pytest.raises(ValueError):
        build_autoencoder(8)


def test_state_dict_roundtrip(model, features):
    model.eval()

    restored = build_autoencoder(8)

    restored.load_state_dict(
        model.state_dict(),
        strict=True,
    )

    restored.eval()

    with torch.no_grad():
        expected = model(features)

        actual = restored(features)

    assert torch.equal(expected, actual)