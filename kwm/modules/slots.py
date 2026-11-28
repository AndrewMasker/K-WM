"""Slot Attention (Locatello et al., 2020), seeded with explicit noise.

The softmax runs over slots, so slots compete for parts of the input set. The
number of slots is only the number of initial draws, so N_s can change between
runs or at test time.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kwm.modules.attention import MLP


class SlotAttention(nn.Module):
    def __init__(self, dim: int, iters: int = 3, eps: float = 1e-8):
        super().__init__()
        self.iters = iters
        self.eps = eps
        self.scale = dim**-0.5
        self.mu = nn.Parameter(torch.zeros(1, 1, dim))
        self.log_sigma = nn.Parameter(torch.zeros(1, 1, dim))
        self.norm_in = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = MLP(dim)

    def init_slots(self, eps: Tensor) -> Tensor:
        """eps (B, N_s, d) standard normal -> initial slots from the learned Gaussian."""
        return self.mu + self.log_sigma.exp() * eps

    def forward(self, inputs: Tensor, eps: Tensor) -> Tensor:
        b, n_s, d = eps.shape
        x = self.norm_in(inputs)
        k, v = self.to_k(x), self.to_v(x)
        slots = self.init_slots(eps)
        for _ in range(self.iters):
            prev = slots
            q = self.to_q(self.norm_slots(slots))
            attn = torch.einsum("bsd,bnd->bsn", q, k) * self.scale
            attn = attn.softmax(dim=1) + self.eps                 # over slots
            attn = attn / attn.sum(dim=-1, keepdim=True)           # weighted mean over inputs
            updates = torch.einsum("bsn,bnd->bsd", attn, v)
            slots = self.gru(updates.reshape(-1, d), prev.reshape(-1, d)).reshape(b, n_s, d)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots
