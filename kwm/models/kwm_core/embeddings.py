"""Token embeddings: patch grids and flat vectors -> tokens of a chosen width.

Each embedding turns raw inputs into a set of tokens at a target width so
tokens from different sources can be stacked into one set and attended over
together. Each adds its own learned modality/token embedding, so attention
can tell which source (and which token) an entry came from. The linear
layers have no bias: the learned embedding is the one constant added to
every token, so nothing else learns the same thing.

- ``PatchPositionEmbedding``: where each patch of a square grid is, plus a
  modality embedding, with no content. ``VisualEmbedding`` adds it to the
  patch features; a module that asks about patches it has not seen, such as
  the observation decoder D, can hold its own at its own width as queries.
- ``VisualEmbedding``: patch tokens -> features + fixed 2D position + modality.
- ``Vec2TokensEmbedding``: one flat vector (such as agent state or an action
  chunk) -> ``n_tokens`` tokens of width ``d_token``, each with its own
  learned embedding.

The perception readout R (perception.py) uses ``VisualEmbedding`` and
``Vec2TokensEmbedding`` to build its keys and values.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .blocks import make_2d_sincos


class PatchPositionEmbedding(nn.Module):
    """Where each patch of a square grid is, and which modality it belongs to: (1 , n_patches , d_out).

    The position code is a fixed 2D sin-cos grid (``make_2d_sincos`` in
    blocks.py) for a square grid of ``n_patches`` patches, in row-major order
    (row by row, left to right). That must match the order the encoder's
    patch tokens come in, as it does for DINOv2's. A learned linear layer
    maps the fixed code to ``d_out``, so the model learns how to use it, and
    one learned modality embedding is added to every patch.

    The output carries no content: one token per patch saying "the patch at
    this place". Each user holds its own instance at its own width, so the
    position code R reads with and the one D asks with are trained
    separately.

    Args:
        d_out: output width (``d_obs`` inside ``VisualEmbedding``).
        n_patches: patches per frame; must be a square number (e.g. 196 = 14 x 14).
        d_pos: width of the sin-cos code; must be divisible by 4.

    Shapes:
        () -> (1 , n_patches , d_out); the leading 1 broadcasts over the batch.
    """

    def __init__(self , d_out: int , n_patches: int , d_pos: int):
        """Build the fixed sin-cos code, its projection and the modality embedding (see the class docstring for the arguments)."""
        super().__init__()

        # Fixed sin-cos code for the patch grid. As a buffer it moves with
        # .to(device) and is saved in the state dict, but is never trained.
        if n_patches < 1:                                                               # must have at least one patch
            raise ValueError(f"n_patches must be a positive square number; got {n_patches}")
        grid_size = int(math.isqrt(n_patches))                                          # patches per side
        if grid_size**2 != n_patches:                                                   # not a square grid
            raise ValueError(f"n_patches must be a positive square number; got {n_patches}")
        self.register_buffer("pos_2d" , make_2d_sincos(grid_size , grid_size , d_pos))  # (n_patches , d_pos)

        # No bias: mod_emb is the one constant added to every token.
        self.pos_proj = nn.Linear(d_pos , d_out , bias=False)          # (n_patches , d_pos) -> (n_patches , d_out), no batch dim
        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_out) * .02)  # (1 , 1 , d_out): one small random vector for every patch

    def forward(self) -> torch.Tensor:
        """The position tokens, (1 , n_patches , d_out). Takes no input: they depend only on the grid.

        Callers add them to (B , n_patches , d_out) tokens, or ``expand`` them
        (and index the patches they want) to use them as queries.
        """
        return self.pos_proj(self.pos_2d) + self.mod_emb  # (n_patches , d_out) + (1 , 1 , d_out) -> (1 , n_patches , d_out)


class VisualEmbedding(nn.Module):
    """Embeds one frame's encoder patch tokens: features + 2D position + modality, at width ``d_obs``.

    The features go through one learned linear layer with no bias. The
    position and the visual modality embedding come from a
    ``PatchPositionEmbedding`` at the same width, held as ``self.position``.

    Args:
        n_patches: patch tokens per frame; must be a square number (e.g. 196 = 14 x 14).
        d_obs: output width, shared with the other modalities' embeddings.
        d_pos: width of the sin-cos code; must be divisible by 4.
        d_viz: encoder feature width (384 for DINOv2 ViT-S/14).

    Shapes:
        (B , n_patches , d_viz) -> (B , n_patches , d_obs)
    """

    def __init__(self , n_patches: int , d_obs: int , d_pos: int , d_viz: int):
        """Build the position embedding and the feature projection (see the class docstring for the arguments)."""
        super().__init__()
        self.n_patches = n_patches                                                               # checked in forward so n_viz == 1 cannot silently broadcast
        self.position = PatchPositionEmbedding(d_out=d_obs , n_patches=n_patches , d_pos=d_pos)  # () -> (1 , n_patches , d_obs): where + that it is visual
        self.viz_proj = nn.Linear(d_viz , d_obs , bias=False)                                    # (B , n_viz , d_viz) -> (B , n_viz , d_obs); no bias, see the module docstring

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(B , n_viz , d_viz) encoder patch tokens -> (B , n_viz , d_obs) observation tokens.

        n_viz must equal n_patches: the position tokens (1 , n_patches , d_obs)
        are broadcast over the batch.
        """
        if x.ndim != 3:                                                                          # fail loudly on accidental (B , 1 , n_patches , d_viz) time slices
            raise ValueError(f"expected 3D visual input (B, n_patches, d_viz), got shape {tuple(x.shape)}")
        if x.shape[1] != self.n_patches:                                                         # fail loudly instead of broadcasting when n_viz == 1
            raise ValueError(f"expected {self.n_patches} visual tokens, got {x.shape[1]}")
        return self.viz_proj(x) + self.position()                                                # what the patch shows + where it is and that it is visual


class Vec2TokensEmbedding(nn.Module):
    """Splits a flat vector into ``n_tokens`` tokens at width ``d_token``.

    Used whenever a single vector (such as Push-T's 4-dim agent state in the
    perception readout R, or a chunked action vector) needs to enter attention
    alongside other tokens. One linear layer maps the vector to all
    ``n_tokens`` tokens at once (``n_tokens * d_token`` outputs), and
    ``forward`` reshapes the result into tokens. Each token comes from its own
    rows of the weight matrix, so each is its own linear function of the
    vector. The layer has no bias; instead, ``mod_emb`` holds one learned
    vector per token, giving each token both its modality and its own identity
    so tokens do not collapse together when the normalized input vector is
    near zero.

    Args:
        d_token: output width of each token (e.g. ``d_obs`` in ``PerceptionReadout``).
        n_tokens: number of tokens to split the vector into.
        d_vec: input vector width (e.g. 4 for Push-T agent state).

    Shapes:
        (B , d_vec) -> (B , n_tokens , d_token)
    """

    def __init__(self , d_token: int , n_tokens: int , d_vec: int):
        """Build the stacked projection and per-token embeddings (see the class docstring for the arguments)."""
        super().__init__()
        if n_tokens < 1:                                                            # must emit at least one token
            raise ValueError(f"n_tokens must be >= 1; got {n_tokens}")
        self.d_token = d_token                                                      # kept for the reshape in forward
        self.n_tokens = n_tokens

        self.mod_emb = nn.Parameter(torch.randn(1 , n_tokens , d_token) * .02)      # (1 , n_tokens , d_token): per-token identity + modality offset

        self.vec_proj_stacked = nn.Linear(d_vec , d_token * n_tokens , bias=False)  # (B , d_vec) -> (B , n_tokens * d_token), all tokens side by side

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(B , d_vec) flat vector -> (B , n_tokens , d_token) tokens.

        The reshape cuts the stacked output into consecutive pieces of width
        ``d_token``: token j is outputs j * d_token up to (j + 1) * d_token.
        """
        if x.ndim != 2:                                                             # fail loudly instead of silently squeezing (B , 1 , d_vec)
            raise ValueError(f"expected 2D input (B, d_vec), got shape {tuple(x.shape)}")
        return self.vec_proj_stacked(x).reshape(x.shape[0] , self.n_tokens , self.d_token) + self.mod_emb  # (B , n_tokens , d_token)
