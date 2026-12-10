"""PyTorch autoencoder for customer behavior anomaly detection."""

import torch
from torch import nn

from src.models.autoencoder_dataset import (
    get_autoencoder_features,
)
from src.utils.config import load_config
from src.utils.reproducibility import (
    configure_cpu_threads,
    configure_deterministic_execution,
    resolve_device,
    set_random_seed,
)


def validate_dimensions(
    input_dim: int,
    hidden_dim: int,
    latent_dim: int,
) -> None:
    """Validate the configured compression architecture."""

    for name, value in [
        ("input_dim", input_dim),
        ("hidden_dim", hidden_dim),
        ("latent_dim", latent_dim),
    ]:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be a positive integer"
            )

    if not 0 < latent_dim < hidden_dim < input_dim:
        raise ValueError(
            "Expected latent_dim < hidden_dim < input_dim"
        )


class CustomerAutoencoder(nn.Module):
    """Compress and reconstruct standardized customer features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
    ) -> None:
        """Initialize the encoder and decoder networks."""

        super().__init__()

        validate_dimensions(
            input_dim,
            hidden_dim,
            latent_dim,
        )

        self.input_dim = input_dim

        self.hidden_dim = hidden_dim

        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def _validate_tensor(
        self,
        values: torch.Tensor,
        expected_dim: int,
    ) -> None:
        """Validate tensor shape, dtype, device and finite values."""

        if not isinstance(values, torch.Tensor):
            raise TypeError(
                "Expected a PyTorch tensor"
            )

        if values.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional tensor"
            )

        if values.shape[0] == 0:
            raise ValueError(
                "Empty tensor batch"
            )

        if values.shape[1] != expected_dim:
            raise ValueError(
                f"Expected {expected_dim} features"
            )

        parameter = next(self.parameters())

        if values.dtype != parameter.dtype:
            raise ValueError(
                "Tensor and model dtype mismatch"
            )

        if values.device != parameter.device:
            raise ValueError(
                "Tensor and model device mismatch"
            )

        if not torch.isfinite(values).all().item():
            raise ValueError(
                "Tensor contains non-finite values"
            )

    def encode(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Compress historical features into latent representations."""

        self._validate_tensor(
            features,
            self.input_dim,
        )

        latent = self.encoder(features)

        if not torch.isfinite(latent).all().item():
            raise ValueError(
                "Encoder produced non-finite values"
            )

        return latent

    def decode(
        self,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct historical features from latent representations."""

        self._validate_tensor(
            latent,
            self.latent_dim,
        )

        reconstructed = self.decoder(latent)

        if not torch.isfinite(
            reconstructed
        ).all().item():
            raise ValueError(
                "Decoder produced non-finite values"
            )

        return reconstructed

    def forward(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct the supplied standardized customer features."""

        latent = self.encode(features)

        return self.decode(latent)


def build_autoencoder(
    input_dim: int,
) -> CustomerAutoencoder:
    """Build the autoencoder using the project configuration."""

    settings = load_config()["modeling"]["autoencoder"]

    if settings["output_activation"] != "linear":
        raise ValueError(
            "Unsupported autoencoder output activation"
        )

    if settings["loss"] != "mse":
        raise ValueError(
            "Unsupported autoencoder loss configuration"
        )

    model = CustomerAutoencoder(
        input_dim=input_dim,
        hidden_dim=settings["hidden_dim"],
        latent_dim=settings["latent_dim"],
    )

    if input_dim != len(get_autoencoder_features()):
        raise ValueError(
            "Input dimension does not match configured features"
        )

    return model


def configure_autoencoder_runtime(
    seed: int | None = None,
) -> torch.device:
    """Configure reproducible CPU-based autoencoder execution."""

    config = load_config()

    settings = config["modeling"]["autoencoder"]

    if seed is None:
        seed = config["project"]["random_seed"]

    device = resolve_device(settings["device"])

    configure_cpu_threads(
        settings["num_threads"]
    )

    configure_deterministic_execution(
        settings["deterministic"]
    )

    set_random_seed(seed)

    return device


def count_trainable_parameters(
    model: nn.Module,
) -> int:
    """Count parameters that participate in gradient training."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )