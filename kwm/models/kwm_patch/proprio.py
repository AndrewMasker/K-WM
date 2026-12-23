"""Proprioception head D_prop for K-WM-Patch: o_hat_prop = D_prop(K) (see docs/method_overview.md, docs/subsystems/decoder.md).

Reads the agent's measured state (pusher position and velocity on Push-T) out
of the unordered set of knowledge tokens K using a single learned content query
and a cross-attention transformer stack.

Paired with the visual patch head ``Decoder`` (``decoder.py``), this forms the
proprioceptive sub-head of ``kwm_patch``'s multimodal observation decoder D
(exposed together via ``KWMPatch.decode``). Keeping it in ``kwm_patch`` rather
than ``kwm_core`` keeps the shared filter free of observation-decoding heads so
learned-target variants (such as ``kwm_lp``) do not instantiate or run it.

What happens in ``ProprioReadout.forward``::

    query (1 , 1 , d_prop) -> expand over batch -> q (B , 1 , d_prop)
    Transformer(x_q=q , x_kv=K)                 -> y (B , 1 , d_prop)
    squeeze(1) -> head                          ->   (B , d_proprio)

Key property:
- **Permutation-invariant over K.** K enters only as keys and values with no
  positional or index embeddings, so reordering K's tokens leaves the predicted
  proprioception unchanged.
"""

from __future__ import annotations

import torch
from torch import nn

from kwm.models.kwm_core.blocks import Transformer , mark_cudagraph_step


class ProprioReadout(nn.Module):
    """Content-query proprioception head D_prop on K -> agent state ``(B, d_proprio)``.

    Args (keyword only, since several consecutive arguments are plain ints):
        d_prop: query token width inside the readout's cross-attention stack;
            must be divisible by ``n_heads``.
        depth: number of cross-attention transformer blocks (>= 1).
        n_heads: attention heads per block; must divide ``d_prop``.
        d_K: knowledge token width (key/value input width).
        d_proprio: target agent-state width (4 on Push-T).
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` (default 0.0).

    Shapes:
        K:       (B , n_K , d_K)
        Returns: (B , d_proprio)
    """

    def __init__(self , * , d_prop: int , depth: int , n_heads: int , d_K: int , d_proprio: int ,
                 hidden_ratio: float = 4.0 , dropout: float = 0.0 , qk_norm: bool = True):
        """Build the learned content query, cross-attention transformer and linear head."""
        super().__init__()
        self.query = nn.Parameter(torch.randn(1 , 1 , d_prop) * .02)              # (1 , 1 , d_prop): learned content query
        self.transformer = Transformer(dim=d_prop , depth=depth , n_heads=n_heads ,
                                       d_x_kv=d_K , hidden_ratio=hidden_ratio , dropout=dropout , qk_norm=qk_norm)
        self.head = nn.Linear(d_prop , d_proprio)                                 # (B , d_prop) -> (B , d_proprio)

    def forward(self , K: torch.Tensor) -> torch.Tensor:
        """Read agent state (B , d_proprio) from knowledge tokens K (B , n_K , d_K)."""
        if K.ndim != 3:                                                           # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        q = self.query.expand(K.shape[0] , -1 , -1)                               # (B , 1 , d_prop): view, not a copy
        mark_cudagraph_step(self.transformer)                                     # safe under compile_mode="reduce-overhead" / "max-autotune"
        y = self.transformer(x_q=q , x_kv=K)                                      # (B , 1 , d_prop): cross-attend into K
        return self.head(y.squeeze(1))                                            # (B , d_proprio): matches single-frame obs["proprio"]
