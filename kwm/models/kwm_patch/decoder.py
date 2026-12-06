"""Vision-only patch decoder D for K-WM-Patch: O_hat_viz = D(K) (see docs/method_overview.md, docs/subsystems/decoder.md).

D predicts frozen visual patch tokens from the unordered set of knowledge
tokens K. It is the visual grounding head behind L_rec_viz (the main guard
against collapse in ``kwm_patch``, since the visual target comes from a frozen
encoder) and produces predicted visual patch tokens for planning.

Agent proprioception is read out separately by ``ProprioReadout`` in
``kwm/models/kwm_core/proprio.py``, keeping D strictly vision-only so visual
grounding variants (``kwm_patch`` vs. ``kwm_lp``) share the exact same proprio
pathway.

What happens in ``Decoder.forward``::

    PatchPositionEmbedding()  (1 , n_patches , d_dec) -> [optional patch_idx] -> visual_q (B , n_vis , d_dec)
    Transformer(x_q=visual_q , x_kv=K)                                        -> y        (B , n_vis , d_dec)
    visual_head(y)                                                            -> visual   (B , n_vis , d_viz)

Key properties:
- **Permutation-invariant over K.** K only enters as keys and values with no
  positional or index embeddings, so reordering K's tokens leaves the decoded
  patches unchanged.
- **No self-attention among queries.** Each patch query cross-attends only to K,
  so decoding any subset of visual patches via ``patch_idx`` gives the exact
  same predictions for those patches as decoding the full grid, at cost linear
  in the number of queried patches.
"""

from __future__ import annotations

import torch
from torch import nn

from kwm.models.kwm_core.blocks import Transformer , mark_cudagraph_step
from kwm.models.kwm_core.embeddings import PatchPositionEmbedding


class Decoder(nn.Module):
    """Vision-only observation decoder D: K -> visual patch tokens ``(B, n_vis, d_viz)``.

    Args (keyword only, since several consecutive arguments are plain ints):
        d_dec: query token width inside the decoder's cross-attention stack;
            must be divisible by ``n_heads``.
        depth: number of cross-attention transformer blocks (>= 1).
        n_heads: attention heads per block; must divide ``d_dec``.
        d_K: knowledge token width (key/value input width).
        n_patches: visual patches per frame, a square grid
            (``PatchPositionEmbedding``).
        d_pos: width of the 2D sin-cos position code; must be divisible by 4.
        d_viz: target visual feature width per patch (384 for DINOv2 ViT-S/14).
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` (default 0.0).

    Shapes:
        K:         (B , n_K , d_K)
        patch_idx: optional 1D ``(M,)`` shared patch indices or 2D ``(B , M)``
            per-example patch indices; ``None`` decodes all ``n_patches``.
        Returns:   ``(B , n_vis , d_viz)`` where ``n_vis`` is ``M`` when
            ``patch_idx`` is given, else ``n_patches``.
    """

    def __init__(self , * , d_dec: int , depth: int , n_heads: int , d_K: int , n_patches: int , d_pos: int ,
                 d_viz: int , hidden_ratio: float = 4.0 , dropout: float = 0.0 , qk_norm: bool = True):
        """Build the patch query embeddings, cross-attention transformer and visual head."""
        super().__init__()
        self.n_patches = n_patches                                                                 # full visual grid size (used when patch_idx is None)

        # Patch query embeddings: fixed 2D position code + learned visual modality offset.
        self.visual_emb = PatchPositionEmbedding(d_out=d_dec , n_patches=n_patches , d_pos=d_pos)  # () -> (1 , n_patches , d_dec)

        # Cross-attention stack: queries of width d_dec attend over K of width d_K (no self-attention among queries).
        self.transformer = Transformer(dim=d_dec , depth=depth , n_heads=n_heads ,
                                       d_x_kv=d_K , hidden_ratio=hidden_ratio , dropout=dropout , qk_norm=qk_norm)

        # Linear projection into the frozen visual encoder's feature space.
        self.visual_head = nn.Linear(d_dec , d_viz)                                                # (B , n_vis , d_dec) -> (B , n_vis , d_viz)

    def forward(self , K: torch.Tensor , patch_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Decode visual patch tokens ``(B , n_vis , d_viz)`` from knowledge tokens ``K``.

        Args:
            K: knowledge tokens, (B , n_K , d_K).
            patch_idx: optional integer indices into ``0 .. n_patches - 1`` to
                decode a subset of visual patches. Pass 1D ``(M,)`` for one
                shared subset across the batch (e.g. planning cost), 2D ``(B , M)``
                for a different subset per batch element (e.g. random or
                change-weighted sampling in training), or ``None`` for all
                ``n_patches``.

        Returns:
            ``(B , n_vis , d_viz)`` predicted visual patch features.
        """
        if K.ndim != 3:                                                                          # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        B = K.shape[0]                                                                           # batch size

        visual_q = self.visual_emb()                                                             # (1 , n_patches , d_dec)
        if patch_idx is None:                                                                    # full grid: broadcast the same queries across the batch
            visual_q = visual_q.expand(B , -1 , -1)                                              # (B , n_patches , d_dec)
        elif patch_idx.ndim == 1:                                                                # shared subset (M,) across the batch
            visual_q = visual_q[: , patch_idx].expand(B , -1 , -1)                               # (B , M , d_dec)
        elif patch_idx.ndim == 2:                                                                # per-example subset (B , M)
            if patch_idx.shape[0] != B:                                                          # batch sizes must match
                raise ValueError(f"expected patch_idx batch size {B}, got {patch_idx.shape[0]}")
            visual_q = visual_q[0][patch_idx]                                                    # (B , M , d_dec)
        else:
            raise ValueError(f"expected 1D (M,) or 2D (B, M) patch_idx, got shape {tuple(patch_idx.shape)}")

        mark_cudagraph_step(self.transformer)                                                    # safe under compile_mode="reduce-overhead" / "max-autotune"
        y = self.transformer(x_q=visual_q , x_kv=K)                                              # (B , n_vis , d_dec): cross-attend into K
        return self.visual_head(y)                                                               # (B , n_vis , d_viz)
