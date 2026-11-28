"""Attention blocks with no positional embeddings.

Without positions, attention is permutation-equivariant over its queries and
permutation-invariant over its keys, which is what lets K and S be sets.
"""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: Optional[int] = None, out: Optional[int] = None):
        super().__init__()
        hidden = hidden or 4 * dim
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out or dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    """Pre-norm residual block: queries attend over a context set, then an MLP."""

    def __init__(self, dim: int, n_heads: int, kv_dim: Optional[int] = None):
        super().__init__()
        kv_dim = kv_dim or dim
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(kv_dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, kdim=kv_dim, vdim=kv_dim, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x: Tensor, context: Tensor, return_weights: bool = False):
        q = self.norm_q(x)
        kv = self.norm_kv(context)
        out, w = self.attn(q, kv, kv, need_weights=return_weights, average_attn_weights=True)
        x = x + out
        x = x + self.mlp(self.norm_mlp(x))
        return (x, w) if return_weights else x


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))
