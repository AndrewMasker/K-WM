"""Observation decoder D for deterministic K-WM: O_hat = D(K) (see docs/det_method_overview.md, docs/subsystems/decoder.md).

D reconstructs observation tokens from the unordered set of knowledge tokens K.
It is the grounding head behind L_rec (the main guard against collapse, since
the visual target comes from a frozen encoder) and also produces the predicted
observations compared against a goal during planning.

What happens in ``Decoder.forward``::

    PatchPositionEmbedding()  (1 , n_patches , d_dec) -> [optional patch_idx] -> visual_q  (B , n_vis , d_dec)
    proprio_emb               (1 , 1 , d_dec)         -> expand over batch    -> proprio_q (B , 1 , d_dec)
    cat([visual_q , proprio_q] , dim=1)               -> Transformer(x_kv=K)  -> y         (B , n_vis + 1 , d_dec)
    split([n_vis , 1] , dim=1)                        -> visual_head          -> visual    (B , n_vis , d_viz)
                                                      -> squeeze + head       -> proprio   (B , d_proprio)

Key properties:
- **Permutation-invariant over K.** K only enters as keys and values with no
  positional or index embeddings, so reordering K's tokens leaves the decoded
  observations unchanged.
- **No self-attention among queries.** Each query cross-attends only to K, so
  decoding any subset of visual patches via ``patch_idx`` gives the exact same
  predictions for those patches as decoding the full grid, at cost linear in
  the number of queried patches.
- **One shared trunk, per-modality heads.** Visual patch queries carry a fixed
  2D sin-cos position code plus a learned modality offset
  (``PatchPositionEmbedding`` in embeddings.py); the proprio query is a single
  learned content query (``proprio_emb``). Both share the cross-attention
  transformer and split into separate linear output heads.
"""

from __future__ import annotations

import torch
from torch import nn

from .blocks import Transformer
from .embeddings import PatchPositionEmbedding


class Decoder(nn.Module):
    """Deterministic K-WM observation decoder D: K -> ``{"visual", "proprio"}``.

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
        d_proprio: target agent-state width (4 on Push-T).
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` (default 0.0).

    Shapes:
        K:         (B , n_K , d_K)
        patch_idx: optional 1D ``(M,)`` shared patch indices or 2D ``(B , M)``
            per-example patch indices; ``None`` decodes all ``n_patches``.
        Returns:   ``{"visual": (B , n_vis , d_viz) , "proprio": (B , d_proprio)}``
            where ``n_vis`` is ``M`` when ``patch_idx`` is given, else ``n_patches``.
    """

    def __init__(self , * , d_dec: int , depth: int , n_heads: int , d_K: int , n_patches: int , d_pos: int ,
                 d_viz: int , d_proprio: int , hidden_ratio: float = 4.0 , dropout: float = 0.0):
        """Build the query embeddings, cross-attention transformer and modality heads (see the class docstring)."""
        super().__init__()
        self.n_patches = n_patches                                                                 # full visual grid size (used when patch_idx is None)

        # Query embeddings: 2D position + visual modality offset, and one learned content query for proprio.
        self.visual_emb = PatchPositionEmbedding(d_out=d_dec , n_patches=n_patches , d_pos=d_pos)  # () -> (1 , n_patches , d_dec)
        self.proprio_emb = nn.Parameter(torch.randn(1 , 1 , d_dec) * .02)                          # (1 , 1 , d_dec): small random start, learned

        # Cross-attention stack: queries of width d_dec attend over K of width d_K (no self-attention among queries).
        self.transformer = Transformer(dim=d_dec , depth=depth , n_heads=n_heads ,
                                       d_x_kv=d_K , hidden_ratio=hidden_ratio , dropout=dropout)

        # Per-modality linear projections to each modality's observation space.
        self.visual_head = nn.Linear(d_dec , d_viz)                                                # (B , n_vis , d_dec) -> (B , n_vis , d_viz)
        self.proprio_head = nn.Linear(d_dec , d_proprio)                                           # (B , d_dec) -> (B , d_proprio)

    def forward(self , K: torch.Tensor , patch_idx: torch.Tensor | None = None) -> dict[str , torch.Tensor]:
        """Decode visual patches and agent state from knowledge tokens ``K``.

        Args:
            K: knowledge tokens, (B , n_K , d_K).
            patch_idx: optional integer indices into ``0 .. n_patches - 1`` to
                decode a subset of visual patches. Pass 1D ``(M,)`` for one
                shared subset across the batch (e.g. planning), 2D ``(B , M)``
                for a different subset per batch element (e.g. change-weighted
                sampling in training), or ``None`` for all ``n_patches``.

        Returns:
            ``{"visual": (B , n_vis , d_viz) , "proprio": (B , d_proprio)}``.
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

        proprio_q = self.proprio_emb.expand(B , -1 , -1)                                         # (1 , 1 , d_dec) -> (B , 1 , d_dec), a view, not a copy
        x_q = torch.cat([visual_q , proprio_q] , dim=1)                                          # (B , n_vis + 1 , d_dec)

        y = self.transformer(x_q=x_q , x_kv=K)                                                   # (B , n_vis + 1 , d_dec): cross-attend into K
        o_visual , o_proprio = y.split([visual_q.shape[1] , 1] , dim=1)                          # visual (B , n_vis , d_dec), proprio (B , 1 , d_dec)

        o_visual = self.visual_head(o_visual)                                                    # (B , n_vis , d_viz)
        o_proprio = self.proprio_head(o_proprio.squeeze(1))                                      # (B , d_proprio): matches 2D single-frame obs["proprio"]

        return {"visual": o_visual , "proprio": o_proprio}
