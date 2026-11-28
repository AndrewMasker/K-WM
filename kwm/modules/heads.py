"""Heads that read a set of tokens."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kwm.modules.attention import CrossAttentionBlock


class SlotProbHead(nn.Module):
    """Each slot attends over a context set and outputs n_g x n_c logits."""

    def __init__(self, dim: int, n_heads: int, n_groups: int, n_options: int, kv_dim: int | None = None):
        super().__init__()
        self.n_groups, self.n_options = n_groups, n_options
        self.block = CrossAttentionBlock(dim, n_heads, kv_dim=kv_dim)
        self.out = nn.Linear(dim, n_groups * n_options)

    def forward(self, slots: Tensor, context: Tensor) -> Tensor:
        h = self.block(slots, context)
        return self.out(h).reshape(*slots.shape[:2], self.n_groups, self.n_options)


class ReadoutHead(nn.Module):
    """Content-query readout (Perceiver IO style): a learned query attends over K."""

    def __init__(self, dim: int, n_heads: int, out_dim: int, n_queries: int = 1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, n_queries, dim) * dim**-0.5)
        self.block = CrossAttentionBlock(dim, n_heads)
        self.out = nn.Linear(dim * n_queries, out_dim)

    def forward(self, k: Tensor) -> Tensor:
        q = self.query.expand(k.shape[0], -1, -1)
        return self.out(self.block(q, k).flatten(1))
