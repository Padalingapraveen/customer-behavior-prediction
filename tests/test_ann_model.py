
"""Unit tests for the PyTorch churn ANN architecture."""

import pytest
import torch
from torch import nn

from src.models.ann_model import ChurnANN, build_ann


@pytest.fixture
def model() -> ChurnANN:
    """Create the configured ANN for testing."""

    torch.manual_seed(42)

    return build_ann(input_dim=60)


def test_configured_architecture(
    model: ChurnANN,
) -> None:
    assert model.input_dim == 60
    assert model.hidden_layers == [128, 64, 32]
    assert model.dropout == 0.3
    assert model.batch_normalization is True


def test_linear_layer_dimensions(
    model: ChurnANN,
) -> None:
    layers = [
        layer
        for layer in model.network
        if isinstance(layer, nn.Linear)
    ]

    dimensions = [
        (layer.in_features, layer.out_features)
        for layer in layers
    ]

    assert dimensions == [
        (60, 128),
        (128, 64),
        (64, 32),
        (32, 1),
    ]


def test_batch_normalization_layers(
    model: ChurnANN,
) -> None:
    layers = [
        layer
        for layer in model.network
        if isinstance(layer, nn.BatchNorm1d)
    ]

    assert len(layers) == 3

    assert [
        layer.num_features for layer in layers
    ] == [128, 64, 32]


def test_relu_layers(model: ChurnANN) -> None:
    assert sum(
        isinstance(layer, nn.ReLU)
        for layer in model.network
    ) == 3


def test_dropout_layers(model: ChurnANN) -> None:
    layers = [
        layer
        for layer in model.network
        if isinstance(layer, nn.Dropout)
    ]

    assert len(layers) == 3

    assert all(layer.p == 0.3 for layer in layers)


def test_no_sigmoid_output_layer(
    model: ChurnANN,
) -> None:
    assert isinstance(model.network[-1], nn.Linear)

    assert not any(
        isinstance(layer, nn.Sigmoid)
        for layer in model.network
    )


def test_forward_shape(model: ChurnANN) -> None:
    features = torch.randn(64, 60)

    logits = model(features)

    assert logits.shape == (64,)
    assert torch.isfinite(logits).all()


def test_dynamic_input_dimension() -> None:
    model = build_ann(input_dim=45)

    output = model(torch.randn(16, 45))

    assert output.shape == (16,)


def test_single_customer_inference(
    model: ChurnANN,
) -> None:
    model.eval()

    with torch.inference_mode():
        output = model(torch.randn(1, 60))

    assert output.shape == (1,)


def test_probability_range(
    model: ChurnANN,
) -> None:
    model.eval()

    with torch.inference_mode():
        probabilities = torch.sigmoid(
            model(torch.randn(32, 60))
        )

    assert torch.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()


def test_deterministic_inference(
    model: ChurnANN,
) -> None:
    model.eval()

    features = torch.randn(16, 60)

    with torch.inference_mode():
        first = model(features)
        second = model(features)

    assert torch.equal(first, second)


def test_backward_propagation(
    model: ChurnANN,
) -> None:
    features = torch.randn(64, 60)

    labels = torch.randint(
        0, 2, (64,)
    ).float()

    criterion = nn.BCEWithLogitsLoss()

    loss = criterion(
        model(features),
        labels,
    )

    assert torch.isfinite(loss)

    loss.backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_optimizer_updates_parameters(
    model: ChurnANN,
) -> None:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    criterion = nn.BCEWithLogitsLoss()

    features = torch.randn(64, 60)

    labels = torch.randint(
        0, 2, (64,)
    ).float()

    before = (
        model.network[0]
        .weight.detach()
        .clone()
    )

    optimizer.zero_grad()

    loss = criterion(
        model(features),
        labels,
    )

    loss.backward()
    optimizer.step()

    after = model.network[0].weight.detach()

    assert not torch.equal(before, after)


@pytest.mark.parametrize(
    "input_dim",
    [0, -1, True, 1.5],
)
def test_invalid_input_dimension(
    input_dim,
) -> None:
    with pytest.raises(ValueError):
        ChurnANN(input_dim, [32])


@pytest.mark.parametrize(
    "hidden_layers",
    [[], [0], [-5], [True], [2.5], None],
)
def test_invalid_hidden_layers(
    hidden_layers,
) -> None:
    with pytest.raises(ValueError):
        ChurnANN(60, hidden_layers)


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 1.5, float("nan"), True],
)
def test_invalid_dropout(dropout) -> None:
    with pytest.raises(ValueError):
        ChurnANN(
            60,
            [32],
            dropout=dropout,
        )


def test_invalid_batch_normalization() -> None:
    with pytest.raises(ValueError):
        ChurnANN(
            60,
            [32],
            batch_normalization="true",
        )


def test_invalid_tensor_dimension(
    model: ChurnANN,
) -> None:
    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        model(torch.randn(60))


def test_invalid_feature_count(
    model: ChurnANN,
) -> None:
    with pytest.raises(
        ValueError,
        match="Expected 60 features",
    ):
        model(torch.randn(16, 50))


def test_empty_input(model: ChurnANN) -> None:
    with pytest.raises(
        ValueError,
        match="empty",
    ):
        model(torch.empty(0, 60))


def test_integer_input(model: ChurnANN) -> None:
    with pytest.raises(
        ValueError,
        match="floating-point",
    ):
        model(
            torch.ones(
                16,
                60,
                dtype=torch.int64,
            )
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_non_finite_input(
    model: ChurnANN,
    value: float,
) -> None:
    features = torch.randn(16, 60)

    features[0, 0] = value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        model(features)


def test_single_sample_training_rejected(
    model: ChurnANN,
) -> None:
    model.train()

    with pytest.raises(
        ValueError,
        match="at least two samples",
    ):
        model(torch.randn(1, 60))


def test_optional_layers_disabled() -> None:
    model = ChurnANN(
        input_dim=10,
        hidden_layers=[16, 8],
        dropout=0.0,
        batch_normalization=False,
    )

    assert not any(
        isinstance(
            layer,
            (nn.Dropout, nn.BatchNorm1d),
        )
        for layer in model.network
    )

    assert model(torch.randn(1, 10)).shape == (1,)


def test_hidden_layer_configuration_is_copied() -> None:
    layers = [32, 16]

    model = ChurnANN(60, layers)

    layers.append(8)

    assert model.hidden_layers == [32, 16]


def test_trainable_parameter_count(
    model: ChurnANN,
) -> None:
    count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert count == 18625


def test_unsupported_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.models.ann_model.load_config",
        lambda: {
            "modeling": {
                "ann": {
                    "activation": "unsupported"
                }
            }
        },
    )

    with pytest.raises(
        ValueError,
        match="Unsupported ANN activation",
    ):
        build_ann(60)
