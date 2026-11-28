"""D: recover observation tokens from K by position queries (docs/subsystems/decoder.md)."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from kwm.modules.attention import CrossAttentionBlock


class ObsDecoder(nn.Module):
    def __init__(self, cfg, out_dims: dict[str, int]):
        super().__init__()
        d = cfg.d
        self.pos = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(s.n_tokens, d) * 0.02) for m, s in cfg.modalities.items()}
        )
        self.modality = nn.ParameterDict({m: nn.Parameter(torch.zeros(1, d)) for m in cfg.modalities})
        self.block = CrossAttentionBlock(d, cfg.n_heads)
        self.out = nn.ModuleDict({m: nn.Linear(d, p) for m, p in out_dims.items()})

    def forward(self, k: Tensor, modality: str, patch_idx: Optional[Tensor] = None) -> Tensor:
        """k (B, N_k, d), patch_idx (B, M) or None for all -> (B, M, p)."""
        q = self.pos[modality] + self.modality[modality]               # (N, d)
        q = q.expand(k.shape[0], -1, -1) if patch_idx is None else q[patch_idx]
        return self.out[modality](self.block(q, k))
