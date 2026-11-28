"""C: probabilities for each slot from the observation; nothing else (docs/subsystems/correction_model.md).

PLACEHOLDER head: each slot attends over K_hat paired with Z. Whether C's logits
should be a residual on P's, and whether C sees the action, are open questions
exposed as config flags.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from kwm.models.kwm.readout import Readout
from kwm.modules.attention import MLP
from kwm.modules.heads import SlotProbHead
from kwm.modules.sampling import probs_from_logits
from kwm.types import Obs


class Corrector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d
        self.uniform_mix = cfg.uniform_mix
        self.readout = Readout(cfg)
        self.pair = nn.Linear(2 * d, d)                 # one context token per (k_hat, z) pair
        self.action_in = MLP(cfg.action_chunk * cfg.action_dim, out=d) if cfg.correct_uses_action else None
        self.head = SlotProbHead(d, cfg.n_heads, cfg.n_groups, cfg.n_options)

    def forward(self, k_hat: Tensor, slots: Tensor, obs: Obs,
                action: Optional[Tensor] = None) -> tuple[Tensor, dict[str, Tensor]]:
        """-> (pi (B, N_s, n_g, n_c), {'z': Z, 'readout_attn': weights})."""
        z, attn = self.readout(k_hat, obs)
        ctx = self.pair(torch.cat([k_hat, z], dim=-1))
        if self.action_in is not None and action is not None:
            ctx = torch.cat([ctx, self.action_in(action.flatten(1))[:, None]], dim=1)
        pi = probs_from_logits(self.head(slots, ctx), self.uniform_mix)
        return pi, {"z": z, "readout_attn": attn}
