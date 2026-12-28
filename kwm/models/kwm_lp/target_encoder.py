"""Stateless visual-only target encoder E for K-WM-Lp: e_{t+1} = E(O_{t+1}^{vis}) (see docs/subsystems/lp_grounding.md).

Encodes a single frame's frozen visual patch tokens into a compact target
vector ``e`` of width ``d_target``, with zero access to the knowledge state K,
actions ``a``, or robot proprioception. Keeping E strictly stateless closes the
loophole where P and C could satisfy RDMReg while ignoring observations; keeping
E visual-only stops it from ignoring the patches and packing exact linear pusher
state into ``e``. The pusher is still visible in the patches, so this alone does
not guarantee that ``e`` encodes the T-block. Agent proprioception is grounded
separately on K via ``kwm_core``'s shared ``ProprioReadout`` (D_prop).

What happens in ``TargetEncoder.forward``::

    visual  (B , n_patches , d_viz) -> VisualEmbedding              -> o_visual (B , n_patches , d_obs)
    queries (1 , n_queries , d_enc) -> expand over batch            -> q        (B , n_queries , d_enc)
    Transformer(x_q=q , x_kv=o_visual)                              -> y        (B , n_queries , d_enc)
    flatten(1) -> projector MLP (no dropout) -> [RepReLU]           -> e        (B , d_target)

Key properties:
- **Visual-only.** Proprioception never enters E; it is decoded from K by
  ``kwm_core``'s shared ``ProprioReadout`` (matching ``kwm_patch``).
- **Separate visual embeddings from R.** E owns its own ``VisualEmbedding`` so
  RDMReg gradients never distort C's perception readout R.
- **No dropout in the projector MLP.** Keeps the final projection into the
  RDMReg target space free of train/eval distribution shift.
"""

from __future__ import annotations

import torch
from torch import nn

from kwm.models.kwm_core.blocks import Transformer, mark_cudagraph_step
from kwm.models.kwm_core.embeddings import VisualEmbedding

from .rdmreg import rep_relu


class TargetEncoder(nn.Module):
    """Stateless visual-only target encoder E: single-frame ``visual`` -> ``(B, d_target)``.

    Args (keyword only, since several consecutive arguments are plain ints):
        d_obs: width E embeds visual patch tokens to.
        n_patches: visual tokens per frame, a square grid (``VisualEmbedding``).
        d_pos: width of the 2D sin-cos position code (``VisualEmbedding``).
        d_viz: frozen visual encoder feature width (384 for DINOv2 ViT-S/14).
        n_queries: learned pooling queries cross-attending over visual tokens.
        d_enc: query token width inside the cross-attention stack; divisible by ``n_heads``.
        depth: number of cross-attention transformer blocks (>= 1).
        n_heads: attention heads per block; must divide ``d_enc``.
        d_proj: hidden width of the 2-layer projector MLP after flattening queries.
        d_target: output embedding width.
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` only (default 0.0).
        qk_norm: per-head QK-Norm inside ``Transformer`` (default True).
        rectify: apply ``RepReLU`` at the output for sparse non-negative targets
            (default True); False returns the dense linear output.
        rep_relu_surrogate: backward surrogate for ``RepReLU`` (``"softplus" | "gelu"``).

    Shapes:
        visual:  ``(B, n_patches, d_viz)``
        Returns: ``(B, d_target)``
    """

    def __init__(
        self,
        *,
        d_obs: int,
        n_patches: int,
        d_pos: int,
        d_viz: int,
        n_queries: int,
        d_enc: int,
        depth: int,
        n_heads: int,
        d_proj: int,
        d_target: int,
        hidden_ratio: float = 4.0,
        dropout: float = 0.0,
        qk_norm: bool = True,
        rectify: bool = True,
        rep_relu_surrogate: str = "softplus",
    ):
        """Build E's visual embedding, pooling queries, transformer, and projector."""
        super().__init__()
        if n_queries < 1:                                                                        # pooling needs at least one query
            raise ValueError(f"n_queries must be >= 1; got {n_queries}")
        self.rectify = bool(rectify)
        self.rep_relu_surrogate = rep_relu_surrogate

        # E owns its own VisualEmbedding so RDMReg never perturbs C's perception readout R.
        self.visual_embedding = VisualEmbedding(n_patches=n_patches, d_obs=d_obs, d_pos=d_pos, d_viz=d_viz)

        self.queries = nn.Parameter(torch.randn(1, n_queries, d_enc) * 0.02)                     # (1, n_queries, d_enc)
        self.transformer = Transformer(
            dim=d_enc, depth=depth, n_heads=n_heads, d_x_kv=d_obs,
            hidden_ratio=hidden_ratio, dropout=dropout, qk_norm=qk_norm,
        )

        # Two-layer projector MLP (no dropout) decouples pooling from the RDMReg bottleneck.
        self.projector = nn.Sequential(
            nn.Linear(n_queries * d_enc, d_proj),                                                # (B, n_queries * d_enc) -> (B, d_proj)
            nn.LayerNorm(d_proj),                                                                # stabilizes pre-RepReLU scale across n_queries/d_proj
            nn.GELU(),
            nn.Linear(d_proj, d_target),                                                         # (B, d_proj) -> (B, d_target)
        )

    def forward(self, visual: torch.Tensor) -> torch.Tensor:
        """Encode one frame's visual patch tokens ``(B, n_patches, d_viz)`` -> target vector ``(B, d_target)``."""
        if visual.ndim != 3:                                                                     # fail loudly on missing batch or patch axis
            raise ValueError(f"expected 3D visual (B, n_patches, d_viz), got shape {tuple(visual.shape)}")
        o_visual = self.visual_embedding(visual)                                                 # (B, n_patches, d_obs)
        q = self.queries.expand(o_visual.shape[0], -1, -1)                                       # (B, n_queries, d_enc): view, not a copy
        mark_cudagraph_step(self.transformer)                                                    # safe under compile_mode="reduce-overhead" / "max-autotune"
        y = self.transformer(x_q=q, x_kv=o_visual)                                               # (B, n_queries, d_enc)
        out = self.projector(y.flatten(1))                                                       # (B, d_target)
        return rep_relu(out, surrogate=self.rep_relu_surrogate) if self.rectify else out
