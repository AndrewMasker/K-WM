"""Content-query visual observation-embedding prediction head H for K-WM-Lp: e_hat = H(K) (see docs/subsystems/lp_grounding.md).

Predicts the visual target encoder's embedding ``e = E(O_vis)`` out of the
unordered set of knowledge tokens K using ``n_queries`` learned content queries
and a thin cross-attention transformer stack.

What happens in ``ObsHead.forward``::

    queries (1 , n_queries , d_head) -> expand over batch -> q (B , n_queries , d_head)
    Transformer(x_q=q , x_kv=K)                           -> y (B , n_queries , d_head)
    flatten(1) -> head (no dropout) -> [RepReLU]          -> e_hat (B , d_target)

Key properties:
- **Permutation-invariant over K.** K enters only as keys and values with no
  positional or index embeddings, so reordering K's tokens leaves ``e_hat``
  unchanged.
- **Thin readout.** Keeping ``depth=1`` and a single linear projection after
  flattening queries leaves dynamics modeling in P and K while matching E's
  multi-query expressivity.
"""

from __future__ import annotations

import torch
from torch import nn

from kwm.models.kwm_core.blocks import Transformer, mark_cudagraph_step

from .rdmreg import rep_relu


class ObsHead(nn.Module):
    """Content-query prediction head H on K -> predicted target embedding ``(B, d_target)``.

    Args (keyword only, since several consecutive arguments are plain ints):
        n_queries: learned content queries cross-attending into K (>= 1).
        d_head: query token width inside H's cross-attention stack; divisible by ``n_heads``.
        depth: number of cross-attention transformer blocks (>= 1).
        n_heads: attention heads per block; must divide ``d_head``.
        d_K: knowledge token width (key/value input width).
        d_target: target embedding width.
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` only (default 0.0).
        qk_norm: per-head QK-Norm inside ``Transformer`` (default True).
        rectify: apply ``RepReLU`` at the output to match E's sparse non-negative
            support (default True); False returns the dense linear output.
        rep_relu_surrogate: backward surrogate for ``RepReLU`` (``"softplus" | "gelu"``).

    Shapes:
        K:       ``(B, n_K, d_K)``
        Returns: ``(B, d_target)``
    """

    def __init__(
        self,
        *,
        n_queries: int,
        d_head: int,
        depth: int,
        n_heads: int,
        d_K: int,
        d_target: int,
        hidden_ratio: float = 4.0,
        dropout: float = 0.0,
        qk_norm: bool = True,
        rectify: bool = True,
        rep_relu_surrogate: str = "softplus",
    ):
        """Build the learned content queries, cross-attention transformer, and linear head."""
        super().__init__()
        if n_queries < 1:                                                                        # readout needs at least one query
            raise ValueError(f"n_queries must be >= 1; got {n_queries}")
        self.rectify = bool(rectify)
        self.rep_relu_surrogate = rep_relu_surrogate

        self.queries = nn.Parameter(torch.randn(1, n_queries, d_head) * 0.02)                    # (1, n_queries, d_head)
        self.transformer = Transformer(
            dim=d_head, depth=depth, n_heads=n_heads, d_x_kv=d_K,
            hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,
        )
        self.head = nn.Linear(n_queries * d_head, d_target)                                      # (B, n_queries * d_head) -> (B, d_target)

    def forward(self, K: torch.Tensor) -> torch.Tensor:
        """Predict target embedding ``(B, d_target)`` from knowledge tokens ``K (B, n_K, d_K)``."""
        if K.ndim != 3:                                                                          # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        q = self.queries.expand(K.shape[0], -1, -1)                                              # (B, n_queries, d_head): view, not a copy
        mark_cudagraph_step(self.transformer)                                                    # safe under compile_mode="reduce-overhead" / "max-autotune"
        y = self.transformer(x_q=q, x_kv=K)                                                      # (B, n_queries, d_head): cross-attend into K
        out = self.head(y.flatten(1))                                                            # (B, d_target)
        return rep_relu(out, surrogate=self.rep_relu_surrogate) if self.rectify else out
