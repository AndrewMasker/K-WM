"""Observation embeddings: frozen-encoder and agent-state features -> tokens of one shared width.

Each class turns one modality's raw features into a set of tokens of width
``d_obs``, so tokens from every modality can be stacked into one set and
attended over together. Each adds its own learned modality embedding, so
attention can tell which modality a token came from. The linear layers have
no bias: the modality embedding is the one constant added to every token, so
nothing else learns the same thing.

- ``VisualEmbedding``: patch tokens -> features + fixed 2D position + modality.
  ``position_tokens()`` gives the position + modality part on its own, for
  queries that ask about a patch without knowing its content.
- ``ProprioEmbedding``: one agent-state vector -> ``n_proprio`` tokens + modality.

The perception readout R (perception.py) uses both to build its keys and
values.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .blocks import make_2d_sincos

class PatchPositionEmbedding(nn.Module):
    def __init__(self , d_obs: int , n_patches: int , d_pos:int):
        super().__init__()
        # Fixed sin-cos code for the patch grid. As a buffer it moves with
        # .to(device) and is saved in the state dict, but is never trained.
        grid_size = int(math.isqrt(n_patches))                                          # patches per side
        if grid_size**2 != n_patches:                                                   # not a square grid
            raise ValueError(f"n_patches must be a square number; got {n_patches}")
        self.register_buffer("pos_2d" , make_2d_sincos(grid_size , grid_size , d_pos))  # (n_patches , d_pos)

        # No biases: mod_emb is the one constant added to every token.
        self.pos_proj = nn.Linear(d_pos , d_obs , bias=False)          # (n_patches , d_pos) -> (n_patches , d_obs), no batch dim
        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_obs) * .02)  # (1 , 1 , d_obs): one small random vector for every visual token

    def forward(self) -> torch.Tensor:
        return self.pos_proj(self.pos_2d) + self.mod_emb

class VisualEmbedding(nn.Module):
    """Embeds one frame's encoder patch tokens: features + 2D position + modality, at width ``d_obs``.

    The position code is a fixed 2D sin-cos grid (``make_2d_sincos`` in
    blocks.py) for a square grid of ``n_patches`` patches, in row-major order
    (row by row, left to right). That must match the order the encoder's
    patch tokens come in, as it does for DINOv2's. A learned linear layer
    maps the fixed code to ``d_obs``, so the model learns how to use it.

    The modality embedding is one learned vector added to every visual
    token, so attention can tell visual tokens from other modalities' tokens.
    ``position_tokens()`` returns the position code plus the modality
    embedding, without any features: one token per patch saying "the visual
    patch at this place". A module that has to ask about a patch it has not
    seen, such as the observation decoder D, can use it as its queries.

    Args:
        n_patches: patch tokens per frame; must be a square number (e.g. 196 = 14 x 14).
        d_obs: output width, shared with the other modalities' embeddings.
        d_pos: width of the sin-cos code; must be divisible by 4.
        d_viz: encoder feature width (384 for DINOv2 ViT-S/14).

    Shapes:
        (B , n_patches , d_viz) -> (B , n_patches , d_obs)
    """

    def __init__(self , n_patches: int , d_obs: int , d_pos: int , d_viz: int):
        """Build the fixed position code and the projections (see the class docstring for the arguments)."""
        super().__init__()

        self.position = PatchPositionEmbedding(d_obs , n_patches , d_pos)
        # No biases: mod_emb is the one constant added to every token.
        self.viz_proj = nn.Linear(d_viz , d_obs , bias=False)          # (B , n_viz , d_viz) -> (B , n_viz , d_obs)

    def position_tokens(self) -> torch.Tensor:
        """Where each patch is, and that it is visual, with no content: (1 , n_patches , d_obs).

        The leading 1 broadcasts over the batch, so callers can add it to
        (B , n_patches , d_obs) tokens or ``expand`` it to B queries.
        """
        return self.pos_proj(self.pos_2d) + self.mod_emb  # (n_patches , d_obs) + (1 , 1 , d_obs) -> (1 , n_patches , d_obs)

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(B , n_viz , d_viz) encoder patch tokens -> (B , n_viz , d_obs) observation tokens.

        n_viz must equal n_patches: the position tokens (1 , n_patches , d_obs)
        are broadcast over the batch.
        """
        return self.viz_proj(x) + self.position()  # what the patch shows + where it is and that it is visual


class ProprioEmbedding(nn.Module):
    """Splits the agent-state vector into ``n_proprio`` observation tokens at width ``d_obs``.

    One linear layer maps the vector to all ``n_proprio`` tokens at once
    (``n_proprio * d_obs`` outputs), and ``forward`` reshapes the result into
    tokens. Each token comes from its own rows of the weight matrix, so each
    is its own linear function of the vector and no position embedding is
    needed. As for the visual tokens, the layer has no bias, and one learned
    modality embedding is added to every proprio token.

    Args:
        d_obs: output width, shared with the other modalities' embeddings.
        n_proprio: number of tokens to split the vector into.
        d_proprio: agent-state width (4 in Push-T: the agent's position and velocity).

    Shapes:
        (B , d_proprio) -> (B , n_proprio , d_obs)
    """

    def __init__(self , d_obs: int , n_proprio: int , d_proprio: int):
        """Build the stacked projection and the modality embedding (see the class docstring for the arguments)."""
        super().__init__()
        self.d_obs = d_obs                                                                 # kept for the reshape in forward
        self.n_proprio = n_proprio

        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_obs) * .02)                      # (1 , 1 , d_obs): one small random vector for every proprio token

        self.proprio_proj_stacked = nn.Linear(d_proprio , d_obs * n_proprio , bias=False)  # (B , d_proprio) -> (B , n_proprio * d_obs), all tokens side by side

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(B , d_proprio) agent state -> (B , n_proprio , d_obs) observation tokens.

        The reshape cuts the stacked output into consecutive pieces of width
        ``d_obs``: token j is outputs j * d_obs up to (j + 1) * d_obs.
        """
        return self.proprio_proj_stacked(x).reshape(x.shape[0] , self.n_proprio , self.d_obs) + self.mod_emb  # (B , n_proprio , d_obs)
