"""Architecture registry and the torch adapter that hides each network's tensor layout.

Adding an architecture = registering a builder returning (nn.Module, input_layout). Nothing in
the inference pipeline or the strategy branches on the architecture.

  "BLC"/"BLF": the module takes [B, L, F] as given by the contract;
  "BCL"/"BFL": the module wants channels first, [B, F, L] (the TCN does).
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

from paper_trading.model.contract import ModelContractError, check_scores
from quant.models.tcn import TCNRankNet

type Builder = Callable[[dict[str, Any], int, int], tuple[nn.Module, str]]

REGISTRY: dict[str, Builder] = {}


def register(name: str) -> Callable[[Builder], Builder]:
    def wrap(builder: Builder) -> Builder:
        REGISTRY[name] = builder
        return builder

    return wrap


@register("tcn_ranknet")
def build_tcn(
    config: dict[str, Any], sequence_length: int, num_features: int
) -> tuple[nn.Module, str]:
    expected = dict(in_channels=num_features, sequence_length=sequence_length)
    for key, value in expected.items():
        if key in config and config[key] != value:
            raise ModelContractError(f"tcn_ranknet config {key}={config[key]} != package {value}")
    module = TCNRankNet(
        in_channels=num_features,
        hidden_channels=config.get("hidden_channels", 16),
        sequence_length=sequence_length,
        dilations=config.get("dilations"),
        dropout=config.get("dropout", 0.1),
    )
    return module, "BFL"


class MLPRanker(nn.Module):
    """Generic MLP over the flattened sequence. Used for exchangeability tests."""

    def __init__(self, sequence_length: int, num_features: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(sequence_length * num_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, F]
        return self.net(x)


class GRURanker(nn.Module):
    """Generic GRU encoder, score read from the last time step."""

    def __init__(self, num_features: int, hidden: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(num_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, F]
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


@register("mlp_ranker")
def build_mlp(
    config: dict[str, Any], sequence_length: int, num_features: int
) -> tuple[nn.Module, str]:
    return MLPRanker(sequence_length, num_features, config.get("hidden", 32)), "BLF"


@register("gru_ranker")
def build_gru(
    config: dict[str, Any], sequence_length: int, num_features: int
) -> tuple[nn.Module, str]:
    return GRURanker(num_features, config.get("hidden", 16)), "BLF"


class TorchRankingModel:
    """Contract adapter: [B, L, F] float32 in, [B] float64 finite scores out."""

    def __init__(
        self,
        module: nn.Module,
        layout: str,
        sequence_length: int,
        num_features: int,
        device: str = "cpu",
    ) -> None:
        if layout not in {"BLF", "BFL"}:
            raise ModelContractError(f"Unknown input layout {layout}")
        self.module = module.to(device).eval()
        self.layout = layout
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.device = device

    def score(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.ndim != 3 or x.shape[1:] != (self.sequence_length, self.num_features):
            raise ModelContractError(
                f"Input {x.shape} != [B, {self.sequence_length}, {self.num_features}]"
            )
        if x.dtype != np.float32:
            raise ModelContractError(f"Input dtype {x.dtype} != float32")
        if len(x) == 0:
            return np.zeros(0)
        if self.layout == "BFL":
            x = np.ascontiguousarray(x.transpose(0, 2, 1))
        with torch.inference_mode():
            out = self.module(torch.from_numpy(x).to(self.device))
        return check_scores(out.reshape(len(x), -1)[:, 0].double().cpu().numpy(), len(x))


def build(
    architecture_type: str, config: dict[str, Any], sequence_length: int, num_features: int
) -> tuple[nn.Module, str]:
    if architecture_type not in REGISTRY:
        raise ModelContractError(
            f"Architecture '{architecture_type}' is not registered ({sorted(REGISTRY)})"
        )
    return REGISTRY[architecture_type](config, sequence_length, num_features)
