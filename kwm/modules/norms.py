"""Per-token normalizations for the knowledge tokens.

Applied after P's update and after F, so iterating P cannot move K out of the
region it was trained on. Which one to use is an open question in the overview;
pick it with the ``norm`` config group, e.g. ``norm=layernorm``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as Fn
from torch import Tensor, nn

from kwm.registry import NORMS


@dataclass
class IdentityNormConfig:
    name: str = "identity"


@dataclass
class LayerNormConfig:
    name: str = "layernorm"
    eps: float = 1e-5
    affine: bool = False


@dataclass
class SimNormConfig:
    name: str = "simnorm"
    group_size: int = 8        # softmax over groups of this many dimensions (TD-MPC2)
    temperature: float = 1.0


@dataclass
class SphereNormConfig:
    name: str = "sphere"
    radius: float = 1.0        # tokens are projected to this L2 norm
    eps: float = 1e-6


@NORMS.register("identity", IdentityNormConfig)
class IdentityNorm(nn.Module):
    def __init__(self, cfg: IdentityNormConfig, dim: int):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x


@NORMS.register("layernorm", LayerNormConfig)
class TokenLayerNorm(nn.Module):
    def __init__(self, cfg: LayerNormConfig, dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=cfg.eps, elementwise_affine=cfg.affine)

    def forward(self, x: Tensor) -> Tensor:
        return self.ln(x)


@NORMS.register("simnorm", SimNormConfig)
class SimNorm(nn.Module):
    def __init__(self, cfg: SimNormConfig, dim: int):
        super().__init__()
        if dim % cfg.group_size:
            raise ValueError(f"SimNorm: dim {dim} is not divisible by group_size {cfg.group_size}")
        self.group_size = cfg.group_size
        self.temperature = cfg.temperature

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        x = x.reshape(*shape[:-1], -1, self.group_size)
        return Fn.softmax(x / self.temperature, dim=-1).reshape(shape)


@NORMS.register("sphere", SphereNormConfig)
class SphereNorm(nn.Module):
    def __init__(self, cfg: SphereNormConfig, dim: int):
        super().__init__()
        self.radius = cfg.radius
        self.eps = cfg.eps

    def forward(self, x: Tensor) -> Tensor:
        return self.radius * x / x.norm(dim=-1, keepdim=True).clamp_min(self.eps)
