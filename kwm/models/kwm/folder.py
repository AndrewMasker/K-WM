"""F: write the step's samples into K_hat; never sees the observation (docs/subsystems/fold_model.md).

Embed, attend, mix, normalize. Equivariant over K and invariant over S, since
there are no positional embeddings. PLACEHOLDER depth: one layer of each.
"""

from __future__ import annotations

from torch import Tensor, nn

from kwm.modules.attention import CrossAttentionBlock, SelfAttentionBlock
from kwm.modules.sampling import PickEmbedding


class Folder(nn.Module):
    def __init__(self, cfg, norm: nn.Module):
        super().__init__()
        d = cfg.d
        self.embed = PickEmbedding(d, cfg.n_groups, cfg.n_options)
        self.attend = CrossAttentionBlock(d, cfg.n_heads)
        self.mix = SelfAttentionBlock(d, cfg.n_heads)
        self.norm = norm

    def forward(self, k_hat: Tensor, slots: Tensor, picks: Tensor) -> Tensor:
        """k_hat (B, N_k, d), slots (B, N_s, d), picks (B, N_s, n_g, n_c) -> K (B, N_k, d)."""
        s = self.embed(slots, picks)
        return self.norm(self.mix(self.attend(k_hat, s)))
