"""Perception readout R: knowledge tokens query the observation tokens (see docs/subsystems/perception.md).

R is the first stage of the correction model C. Each of P's predicted
knowledge tokens K̂ issues one query ("this is what I am looking for, and
where I expect it now"), cross-attends over every observation token, and
gets back one perception token, paired one-to-one with it. A few extra
learned global queries, not tied to any knowledge token, read the same
observation tokens and come back alongside.

The observation tokens come from two modalities, each embedded to one
shared width ``d_obs`` before the attention:

- visual: the frozen encoder's raw patch tokens (not PCA'd; the PCA belongs
  to the grounding target only), plus a fixed 2D sin-cos position code and
  a learned modality embedding (``VisualEmbedding``).
- proprio: the agent-state vector, split into ``n_proprio`` tokens by one
  linear layer, plus a learned modality embedding (``ProprioEmbedding``).

What happens in ``PerceptionReadout.forward``::

    obs["visual"]  (B , n_viz , d_viz)   -> VisualEmbedding   -> (B , n_viz , d_obs)
    obs["proprio"] (B , d_proprio)       -> ProprioEmbedding  -> (B , n_proprio , d_obs)
                                            concatenated keys and values (B , n_viz + n_proprio , d_obs)
    K              (B , n_K , d_K)       + global queries     -> queries (B , n_K + n_glob , d_K)
    one cross-attention                                       -> (B , n_K + n_glob , d_K)
    split                                                     -> z_obs (B , n_K , d_K) and z_glob (B , n_glob , d_K)

There is no self-attention among the queries, so each perception token
depends only on its own knowledge token and the observation, and stays tied
to that token.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .blocks import make_2d_sincos , MultiHeadAttention


class VisualEmbedding(nn.Module):
    """Embeds one frame's encoder patch tokens: features + 2D position + modality, at width ``d_obs``.

    The position code is a fixed 2D sin-cos grid (``make_2d_sincos`` in
    blocks.py) for a square grid of ``n_patches`` patches, in row-major order
    (row by row, left to right). That must match the order the encoder's
    patch tokens come in, as it does for DINOv2's. A learned linear layer
    maps the fixed code to ``d_obs``, so the model learns how to use it.

    The modality embedding is one learned vector added to every visual
    token, so the attention can tell visual tokens from proprio tokens.

    Args:
        n_patches: patch tokens per frame; must be a square number (e.g. 196 = 14 x 14).
        d_obs: output width, shared with the other modalities.
        d_pos: width of the sin-cos code; must be divisible by 4.
        d_viz: encoder feature width (384 for DINOv2 ViT-S/14).

    Shapes:
        (B , n_patches , d_viz) -> (B , n_patches , d_obs)
    """

    def __init__(self , n_patches: int , d_obs: int , d_pos: int , d_viz: int):
        """Build the fixed position code and the projections (see the class docstring for the arguments)."""
        super().__init__()

        # Fixed sin-cos code for the patch grid. As a buffer it moves with
        # .to(device) and is saved in the state dict, but is never trained.
        grid_size = int(math.isqrt(n_patches))                                          # patches per side
        if grid_size**2 != n_patches:                                                   # not a square grid
            raise ValueError(f"n_patches must be a square number; got {n_patches}")
        self.register_buffer("pos_2d" , make_2d_sincos(grid_size , grid_size , d_pos))  # (n_patches , d_pos)

        self.pos_proj = nn.Linear(d_pos , d_obs)                       # (n_patches , d_pos) -> (n_patches , d_obs), no batch dim
        self.viz_proj = nn.Linear(d_viz , d_obs)                       # (B , n_viz , d_viz) -> (B , n_viz , d_obs)

        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_obs) * .02)  # (1 , 1 , d_obs): one small random vector for every visual token

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(B , n_viz , d_viz) encoder patch tokens -> (B , n_viz , d_obs) observation tokens.

        n_viz must equal n_patches: the position code (n_patches , d_obs) and
        the modality embedding (1 , 1 , d_obs) are broadcast over the batch.
        """
        return self.viz_proj(x) + self.pos_proj(self.pos_2d) + self.mod_emb  # what the patch shows + where it is + that it is visual


class ProprioEmbedding(nn.Module):
    """Splits the agent-state vector into ``n_proprio`` observation tokens at width ``d_obs``.

    One linear layer maps the vector to all ``n_proprio`` tokens at once
    (``n_proprio * d_obs`` outputs), and ``forward`` reshapes the result into
    tokens. Each token comes from its own rows of the weight matrix, so the
    tokens differ without needing a position embedding. As for the visual
    tokens, one learned modality embedding is added to every proprio token.

    Args:
        d_obs: output width, shared with the other modalities.
        n_proprio: number of tokens to split the vector into.
        d_proprio: agent-state width (4 in Push-T: the agent's position and velocity).

    Shapes:
        (B , d_proprio) -> (B , n_proprio , d_obs)
    """

    def __init__(self , d_obs: int , n_proprio: int , d_proprio: int):
        """Build the stacked projection and the modality embedding (see the class docstring for the arguments)."""
        super().__init__()
        self.d_obs = d_obs                                                    # kept for the reshape in forward
        self.n_proprio = n_proprio

        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_obs) * .02)         # (1 , 1 , d_obs): one small random vector for every proprio token

        self.proprio_proj_stacked = nn.Linear(d_proprio , d_obs * n_proprio)  # (B , d_proprio) -> (B , n_proprio * d_obs), all tokens side by side

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(B , d_proprio) agent state -> (B , n_proprio , d_obs) observation tokens.

        The reshape cuts the stacked output into consecutive pieces of width
        ``d_obs``: token j is outputs j * d_obs up to (j + 1) * d_obs.
        """
        return self.proprio_proj_stacked(x).reshape(x.shape[0] , self.n_proprio , self.d_obs) + self.mod_emb  # (B , n_proprio , d_obs)


class PerceptionReadout(nn.Module):
    """Perception readout R: one perception token per knowledge token, read out of one observation.

    Each knowledge token is a query as it is (the attention applies its own
    LayerNorm and projection), so it looks for what it holds, where it
    expects to find it. ``n_glob`` learned global queries are appended to
    the knowledge tokens. They are the same for every batch element and
    every step, and read what the observation holds that no single knowledge
    token asked for.

    The attention output is returned as is, never added to K: R only reads
    the observation, and C's head decides what to do with what it read.

    Args:
        d_obs: shared width every observation token is embedded to; the
            attention's key and value input width.
        n_glob: number of learned global queries.
        d_K: knowledge token width; also the attention's inner and output
            width, so it must be divisible by ``n_heads``.
        n_heads: attention heads.
        visual_args: ``{"n_patches": ... , "d_pos": ... , "d_viz": ...}``,
            passed on to ``VisualEmbedding``.
        proprio_args: ``{"n_proprio": ... , "d_proprio": ...}``, passed on
            to ``ProprioEmbedding``.
    """

    def __init__(self , d_obs: int , n_glob: int , d_K: int , n_heads: int , visual_args: dict , proprio_args: dict):
        """Build both embeddings, the cross-attention and the global queries (see the class docstring for the arguments)."""
        super().__init__()
        self.n_glob = n_glob                                     # global queries, not tied to any knowledge token

        # Per-modality sizes (see VisualEmbedding and ProprioEmbedding).
        n_patches = visual_args["n_patches"]                     # visual tokens per frame, a square grid
        d_pos     = visual_args["d_pos"]                         # width of the sin-cos position code
        d_viz     = visual_args["d_viz"]                         # encoder feature width
        n_proprio = proprio_args["n_proprio"]                    # tokens the agent state is split into
        d_proprio = proprio_args["d_proprio"]                    # agent-state width

        self.visual_embedding = VisualEmbedding(n_patches , d_obs , d_pos , d_viz)  # (B , n_viz , d_viz) -> (B , n_viz , d_obs)
        self.proprio_embedding = ProprioEmbedding(d_obs , n_proprio , d_proprio)    # (B , d_proprio) -> (B , n_proprio , d_obs)

        # Queries of width d_K attend over keys and values of width d_obs, and
        # the output comes back at width d_K, one row per query.
        self.attention = MultiHeadAttention(d_K , d_obs , d_K , n_heads)

        self.x_q_glob = nn.Parameter(torch.randn(1 , n_glob , d_K) * .02)  # (1 , n_glob , d_K): small random start, learned

    def forward(self , obs: dict , K: torch.Tensor , return_attn: bool = False) -> tuple[torch.Tensor , torch.Tensor , torch.Tensor | None]:
        """(observation , predicted knowledge tokens K̂) -> (z_obs , z_glob , attention weights).

        Args:
            obs: one frame's observation, ``{"visual": (B , n_viz , d_viz) , "proprio": (B , d_proprio)}``,
                where "visual" is the encoder's raw patch tokens and n_viz = n_patches.
            K: P's predicted knowledge tokens K̂, (B , n_K , d_K). Each one is a query.
            return_attn: also return the attention weights, for the entropy
                diagnostic. Slower: the attention is then computed by hand
                instead of with F.scaled_dot_product_attention (blocks.py).

        Returns:
            z_obs: (B , n_K , d_K), perception token i read by knowledge token i.
            z_glob: (B , n_glob , d_K), read by the global queries.
            attn: (B , n_heads , n_K + n_glob , n_viz + n_proprio) softmax
                weights over the observation tokens, or None.
        """
        # Keys and values: both modalities embedded to width d_obs, as one set of tokens.
        o_visual = self.visual_embedding(obs["visual"])     # (B , n_viz , d_viz) -> (B , n_viz , d_obs)
        o_proprio = self.proprio_embedding(obs["proprio"])  # (B , d_proprio) -> (B , n_proprio , d_obs)
        x_kv = torch.cat([o_visual , o_proprio] , dim=1)    # (B , n_viz + n_proprio , d_obs)

        # Queries: the knowledge tokens first, then the global queries, shared across the batch.
        x_q_glob = self.x_q_glob.expand(K.shape[0] , -1 , -1)  # (1 , n_glob , d_K) -> (B , n_glob , d_K), a view, not a copy
        x_q = torch.cat([K , x_q_glob] , dim=1)                # (B , n_K + n_glob , d_K)

        # One cross-attention with no self-attention among the queries, so
        # each output row depends only on its own query and the observation.
        z , attn = self.attention(x_q , x_kv , return_attn)           # (B , n_K + n_glob , d_K), and the weights or None
        z_obs , z_glob = z.split([K.shape[1] , self.n_glob] , dim=1)  # first n_K rows pair with K's tokens, the rest are global

        return z_obs , z_glob , attn
