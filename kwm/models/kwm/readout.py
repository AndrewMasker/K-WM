"""R: each predicted knowledge token queries the observation tokens (docs/subsystems/perception.md)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kwm.modules.attention import CrossAttentionBlock
from kwm.types import Obs


class Readout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d
        self.proj = nn.ModuleDict({m: nn.Linear(s.dim, d) for m, s in cfg.modalities.items()})
        self.pos = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(1, s.n_tokens, d) * 0.02) for m, s in cfg.modalities.items()}
        )
        self.modality = nn.ParameterDict({m: nn.Parameter(torch.zeros(1, 1, d)) for m in cfg.modalities})
        self.block = CrossAttentionBlock(d, cfg.n_heads)

    def forward(self, k_hat: Tensor, obs: Obs) -> tuple[Tensor, Tensor]:
        """-> (Z (B, N_k, d), attention weights (B, N_k, sum N_m)). Missing modalities are skipped."""
        tokens = [self.proj[m](x) + self.pos[m] + self.modality[m] for m, x in obs.items() if m in self.proj]
        if not tokens:
            raise ValueError(f"Readout got no known modality; expected one of {list(self.proj)}")
        z, w = self.block(k_hat, torch.cat(tokens, dim=1), return_weights=True)
        return z, w
