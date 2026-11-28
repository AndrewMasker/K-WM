"""The grounding target: frozen tokens, LayerNorm'd and optionally PCA-reduced.

No trained parameter touches the target, which is what keeps K from collapsing
(docs/subsystems/decoder.md). The goal frame for planning goes through the same map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as Fn
from torch import Tensor, nn


@dataclass
class TargetConfig:
    layernorm: bool = True           # parameter-free LayerNorm per token
    pca_dim: Optional[int] = None    # 64 to 128 in the docs; None keeps the full width
    pca_path: Optional[str] = None   # file written by kwm.data.pca.fit_pca


class TargetTransform(nn.Module):
    def __init__(self, cfg: TargetConfig, in_dim: int):
        super().__init__()
        self.layernorm = cfg.layernorm
        self.out_dim = cfg.pca_dim or in_dim
        self.register_buffer("pca_mean", torch.zeros(in_dim))
        self.register_buffer("pca_components", torch.eye(in_dim)[: self.out_dim].T.contiguous())
        if cfg.pca_dim is not None and cfg.pca_path is not None:
            state = torch.load(cfg.pca_path, map_location="cpu")
            self.pca_mean.copy_(state["mean"])
            self.pca_components.copy_(state["components"][:, : cfg.pca_dim])

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        if self.layernorm:
            x = Fn.layer_norm(x, x.shape[-1:])
        return (x - self.pca_mean) @ self.pca_components
