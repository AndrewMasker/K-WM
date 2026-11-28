"""P: predict K_hat, the slots Q and P's probabilities pi_hat (docs/subsystems/prediction_model.md).

PLACEHOLDER architecture: one self-attention block over K plus an action token.
It has the right inputs, outputs and set symmetries so the interface runs end
to end; depth, width and how a chunk enters are still to be designed.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from kwm.modules.attention import MLP, SelfAttentionBlock
from kwm.modules.heads import SlotProbHead
from kwm.modules.sampling import probs_from_logits
from kwm.modules.slots import SlotAttention


class Predictor(nn.Module):
    def __init__(self, cfg, norm: nn.Module):
        super().__init__()
        d = cfg.d
        self.uniform_mix = cfg.uniform_mix
        self.action_in = MLP(cfg.action_chunk * cfg.action_dim, out=d)
        self.no_action = nn.Parameter(torch.zeros(1, 1, d))   # first step of an episode
        self.update = nn.ModuleList(SelfAttentionBlock(d, cfg.n_heads) for _ in range(cfg.p_layers))
        self.norm = norm
        self.slot_maker = SlotAttention(d, iters=cfg.slot_iters)
        self.head = SlotProbHead(d, cfg.n_heads, cfg.n_groups, cfg.n_options)

    def forward(self, k: Tensor, action: Optional[Tensor], eps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """k (B, N_k, d), action (B, chunk, d_a) or None, eps (B, N_s, d) -> (k_hat, slots, pi_hat)."""
        n_k = k.shape[1]
        a = self.no_action.expand(k.shape[0], -1, -1) if action is None else self.action_in(action.flatten(1))[:, None]
        x = torch.cat([k, a], dim=1)
        for blk in self.update:
            x = blk(x)                        # residual, so "nothing changes" is the default
        k_hat = self.norm(x[:, :n_k])
        slots = self.slot_maker(k_hat, eps)
        return k_hat, slots, self.probs(k_hat, slots)

    def probs(self, k_hat: Tensor, slots: Tensor) -> Tensor:
        """pi_hat (B, N_s, n_g, n_c) from K_hat and Q alone."""
        return probs_from_logits(self.head(slots, k_hat), self.uniform_mix)
