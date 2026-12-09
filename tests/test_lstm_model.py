"""Tests for packed LSTM purchase timing architecture."""

import pytest
import torch
from torch import nn

from src.models.lstm_model import (
    PurchaseTimingLSTM,
    build_lstm,
    configure_lstm_runtime,
)


@pytest.fixture
def model():
    torch.manual_seed(42)

    return build_lstm(11)


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(42)

    features = torch.randn(
        (4, 7, 11),
        generator=generator,
    )

    lengths = torch.tensor(
        [5, 3, 7, 1],
        dtype=torch.long,
    )

    return features, lengths


def test_model_type(model):
    assert isinstance(model, nn.Module)

    assert isinstance(
        model,
        PurchaseTimingLSTM,
    )


def test_architecture_configuration(model):
    assert model.input_dim == 11

    assert model.hidden_size == 32

    assert model.num_layers == 1

    assert model.horizon == 90

    assert model.max_sequence_length == 100


def test_recurrent_configuration(model):
    assert model.lstm.input_size == 11

    assert model.lstm.hidden_size == 32

    assert model.lstm.num_layers == 1

    assert model.lstm.batch_first

    assert not model.lstm.bidirectional


def test_dropout_configuration(model):
    assert model.lstm.dropout == 0.0

    assert model.dropout.p == pytest.approx(0.2)


def test_regression_head(model):
    assert model.regression_head.in_features == 32

    assert model.regression_head.out_features == 1


def test_parameter_count(model):
    count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert count == 5793


def test_forward_shape(model, inputs):
    features, lengths = inputs

    predictions = model(
        features,
        lengths,
    )

    assert predictions.shape == (4,)


def test_prediction_dtype(model, inputs):
    predictions = model(*inputs)

    assert predictions.dtype == torch.float32


def test_prediction_bounds(model, inputs):
    predictions = model(*inputs)

    assert torch.all(predictions >= 0)

    assert torch.all(predictions <= 90)


def test_finite_predictions(model, inputs):
    predictions = model(*inputs)

    assert torch.isfinite(predictions).all()


def test_single_customer(model, inputs):
    features, lengths = inputs

    predictions = model(
        features[:1],
        lengths[:1],
    )

    assert predictions.shape == (1,)


def test_single_event(model):
    features = torch.randn(1, 1, 11)

    lengths = torch.tensor([1])

    predictions = model(
        features,
        lengths,
    )

    assert predictions.shape == (1,)


def test_maximum_sequence_length(model):
    features = torch.randn(2, 100, 11)

    lengths = torch.tensor([100, 50])

    predictions = model(
        features,
        lengths,
    )

    assert predictions.shape == (2,)


def test_unsorted_lengths(model, inputs):
    model.eval()

    features, lengths = inputs

    with torch.no_grad():

        original = model(
            features,
            lengths,
        )

        order = torch.argsort(
            lengths,
            descending=True,
        )

        sorted_predictions = model(
            features[order],
            lengths[order],
        )

    torch.testing.assert_close(
        original[order],
        sorted_predictions,
    )


def test_customer_order_preserved(model, inputs):
    model.eval()

    features, lengths = inputs

    with torch.no_grad():

        batched = model(
            features,
            lengths,
        )

        individual = torch.cat(
            [
                model(
                    features[index:index + 1],
                    lengths[index:index + 1],
                )
                for index in range(len(lengths))
            ]
        )

    torch.testing.assert_close(
        batched,
        individual,
    )


def test_padding_value_independence(model, inputs):
    model.eval()

    features, lengths = inputs

    modified = features.clone()

    for index, length in enumerate(lengths):

        modified[index, length:] = 10000.0

    with torch.no_grad():

        original = model(
            features,
            lengths,
        )

        changed = model(
            modified,
            lengths,
        )

    torch.testing.assert_close(
        original,
        changed,
        rtol=0,
        atol=0,
    )


def test_extra_padding_independence(model, inputs):
    model.eval()

    features, lengths = inputs

    extended = torch.cat(
        [
            features,
            torch.zeros(4, 10, 11),
        ],
        dim=1,
    )

    with torch.no_grad():

        original = model(
            features,
            lengths,
        )

        changed = model(
            extended,
            lengths,
        )

    torch.testing.assert_close(
        original,
        changed,
    )


def test_input_unchanged(model, inputs):
    features, lengths = inputs

    original_features = features.clone()

    original_lengths = lengths.clone()

    model(
        features,
        lengths,
    )

    assert torch.equal(
        original_features,
        features,
    )

    assert torch.equal(
        original_lengths,
        lengths,
    )


def test_deterministic_inference(model, inputs):
    model.eval()

    with torch.no_grad():

        first = model(*inputs)

        second = model(*inputs)

    assert torch.equal(first, second)


def test_training_dropout(model, inputs):
    model.train()

    torch.manual_seed(42)

    first = model(*inputs)

    torch.manual_seed(43)

    second = model(*inputs)

    assert not torch.equal(
        first,
        second,
    )


def test_gradient_propagation(model, inputs):
    model.train()

    predictions = model(*inputs)

    targets = torch.tensor(
        [10.0, 20.0, 30.0, 40.0]
    )

    loss = nn.SmoothL1Loss()(
        predictions,
        targets,
    )

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_padding_gradients_are_zero(model, inputs):
    features, lengths = inputs

    features = (
        features.clone()
        .requires_grad_(True)
    )

    predictions = model(
        features,
        lengths,
    )

    predictions.sum().backward()

    for index, length in enumerate(lengths):

        assert torch.all(
            features.grad[index, length:] == 0
        )


def test_optimizer_step(model, inputs):
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    original = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    predictions = model(*inputs)

    targets = torch.tensor(
        [5.0, 15.0, 25.0, 35.0]
    )

    loss = nn.SmoothL1Loss()(
        predictions,
        targets,
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            original,
            model.parameters(),
        )
    )

    assert all(
        torch.isfinite(parameter).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize(
    "shape",
    [
        (4, 11),
        (4, 7, 10),
        (0, 7, 11),
        (4, 0, 11),
        (4, 101, 11),
    ],
)
def test_invalid_feature_shape(
    model,
    shape,
):
    features = torch.zeros(shape)

    lengths = torch.tensor(
        [1, 1, 1, 1]
    )

    with pytest.raises(ValueError):

        model(
            features,
            lengths,
        )


def test_invalid_feature_type(model, inputs):
    _, lengths = inputs

    with pytest.raises(TypeError):

        model([], lengths)


def test_invalid_lengths_type(model, inputs):
    features, _ = inputs

    with pytest.raises(TypeError):

        model(features, [5, 3, 7, 1])


def test_invalid_feature_dtype(model, inputs):
    features, lengths = inputs

    with pytest.raises(ValueError):

        model(
            features.double(),
            lengths,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_features(
    model,
    inputs,
    value,
):
    features, lengths = inputs

    features[0, 0, 0] = value

    with pytest.raises(ValueError):

        model(
            features,
            lengths,
        )


@pytest.mark.parametrize(
    "lengths",
    [
        torch.tensor([0, 3, 7, 1]),
        torch.tensor([-1, 3, 7, 1]),
        torch.tensor([8, 3, 7, 1]),
        torch.tensor([5, 3, 7]),
        torch.tensor([[5, 3, 7, 1]]),
        torch.tensor([5.0, 3.0, 7.0, 1.0]),
    ],
)
def test_invalid_sequence_lengths(
    model,
    inputs,
    lengths,
):
    features, _ = inputs

    with pytest.raises(ValueError):

        model(
            features,
            lengths,
        )


@pytest.mark.parametrize(
    "input_dim",
    [0, -1, True, 1.5],
)
def test_invalid_input_dimension(input_dim):
    with pytest.raises(ValueError):

        build_lstm(input_dim)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_size", 0),
        ("hidden_size", True),
        ("num_layers", 0),
        ("horizon", 0),
        ("max_sequence_length", 0),
        ("dropout", -0.1),
        ("dropout", 1.0),
        ("dropout", float("nan")),
        ("dropout", True),
    ],
)
def test_invalid_architecture_settings(
    field,
    value,
):
    settings = {
        "input_dim": 11,
        "hidden_size": 32,
        "num_layers": 1,
        "dropout": 0.2,
        "horizon": 90,
        "max_sequence_length": 100,
    }

    settings[field] = value

    with pytest.raises(ValueError):

        PurchaseTimingLSTM(**settings)


def test_multiple_recurrent_layers():
    model = PurchaseTimingLSTM(
        input_dim=11,
        hidden_size=32,
        num_layers=2,
        dropout=0.2,
        horizon=90,
        max_sequence_length=100,
    )

    assert model.lstm.num_layers == 2

    assert model.lstm.dropout == pytest.approx(
        0.2
    )

    predictions = model(
        torch.randn(3, 5, 11),
        torch.tensor([5, 3, 1]),
    )

    assert predictions.shape == (3,)


def test_dynamic_input_dimension():
    model = build_lstm(5)

    predictions = model(
        torch.randn(2, 3, 5),
        torch.tensor([3, 1]),
    )

    assert predictions.shape == (2,)


def test_state_dict_restoration(model, inputs):
    model.eval()

    restored = build_lstm(11)

    restored.load_state_dict(
        model.state_dict(),
        strict=True,
    )

    restored.eval()

    with torch.no_grad():

        expected = model(*inputs)

        actual = restored(*inputs)

    assert torch.equal(
        expected,
        actual,
    )


@pytest.fixture
def runtime_state():
    """Restore global runtime settings after configuration tests."""

    import random

    import numpy as np

    python_state = random.getstate()

    numpy_state = np.random.get_state()

    torch_state = torch.random.get_rng_state()

    threads = torch.get_num_threads()

    deterministic = (
        torch.are_deterministic_algorithms_enabled()
    )

    warn_only = (
        torch.is_deterministic_algorithms_warn_only_enabled()
    )

    yield

    random.setstate(python_state)

    np.random.set_state(numpy_state)

    torch.random.set_rng_state(torch_state)

    torch.set_num_threads(threads)

    torch.use_deterministic_algorithms(
        deterministic,
        warn_only=warn_only,
    )


def test_runtime_configuration(runtime_state):
    device = configure_lstm_runtime()

    assert device.type == "cpu"

    assert torch.get_num_threads() == 4

    assert (
        torch.are_deterministic_algorithms_enabled()
    )

    assert torch.initial_seed() == 42


def test_custom_runtime_seed(runtime_state):
    configure_lstm_runtime(seed=123)

    assert torch.initial_seed() == 123


def test_reproducible_initialization(runtime_state):
    configure_lstm_runtime(seed=42)

    first = build_lstm(11)

    configure_lstm_runtime(seed=42)

    second = build_lstm(11)

    for name, parameter in first.state_dict().items():

        assert torch.equal(
            parameter,
            second.state_dict()[name],
        )


def test_invalid_runtime_seed(runtime_state):
    with pytest.raises(ValueError):

        configure_lstm_runtime(seed=-1)