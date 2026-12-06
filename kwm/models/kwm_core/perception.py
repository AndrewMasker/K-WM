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
  a learned modality embedding (``VisualEmbedding`` in embeddings.py).
- proprio: the agent-state vector, split into ``n_proprio`` tokens by one
  linear layer, plus per-token learned embeddings (``Vec2TokensEmbedding`` in
  embeddings.py).

What happens in ``PerceptionReadout.forward``::

    obs["visual"]  (B , n_viz , d_viz)   -> VisualEmbedding     -> (B , n_viz , d_obs)
    obs["proprio"] (B , d_proprio)       -> Vec2TokensEmbedding -> (B , n_proprio , d_obs)
                                            concatenated keys and values (B , n_viz + n_proprio , d_obs)
    K              (B , n_K , d_K)       + global queries       -> queries (B , n_K + n_glob , d_K)
    one cross-attention                                         -> (B , n_K + n_glob , d_K)
    split + z_norm                                              -> z_obs (B , n_K , d_K) and z_glob (B , n_glob , d_K)

There is no self-attention among the queries, so each perception token
depends only on its own knowledge token and the observation, and stays tied
to that token.
"""

from __future__ import annotations

import torch
from torch import nn

from .blocks import MultiHeadAttention
from .embeddings import VisualEmbedding , Vec2TokensEmbedding
from .norms import make_K_norm


class PerceptionReadout(nn.Module):
    """Perception readout R: one perception token per knowledge token, read out of one observation.

    Each knowledge token is a query as it is (the attention applies its own
    LayerNorm and projection), so it looks for what it holds, where it
    expects to find it. ``n_glob`` learned global queries are appended to
    the knowledge tokens. They are the same for every batch element and
    every step, and read what the observation holds that no single knowledge
    token asked for.

    The attention output is normalized with ``z_norm`` and returned as is,
    never added to K: R only reads the observation, and C's head decides what
    to do with what it read.

    Args (keyword only, since several consecutive arguments are plain ints):
        d_obs: shared width every observation token is embedded to; the
            attention's key and value input width.
        n_glob: number of learned global queries.
        d_K: knowledge token width; also the attention's inner and output
            width, so it must be divisible by ``n_heads``.
        n_heads: attention heads.
        n_patches: visual tokens per frame, a square grid (``VisualEmbedding``).
        d_pos: width of the sin-cos position code (``VisualEmbedding``).
        d_viz: encoder feature width (``VisualEmbedding``).
        n_proprio: tokens the agent state is split into (``Vec2TokensEmbedding``).
        d_proprio: agent-state width (``Vec2TokensEmbedding``).
        norm: idempotent per-token norm applied to ``z_obs`` and ``z_glob``
            (``"layernorm" | "rmsnorm" | "sphericalnorm"``, see norms.py).
    """

    def __init__(self , * , d_obs: int , n_glob: int , d_K: int , n_heads: int ,
                 n_patches: int , d_pos: int , d_viz: int , n_proprio: int , d_proprio: int , norm: str ,
                 qk_norm: bool = True):
        """Build both embeddings, the cross-attention and the global queries (see the class docstring for the arguments)."""
        super().__init__()
        if n_glob < 0:                                                                                          # 0 is allowed (no global queries), negatives are not
            raise ValueError(f"n_glob must be >= 0; got {n_glob}")
        self.n_glob = n_glob  # global queries, not tied to any knowledge token

        self.visual_embedding = VisualEmbedding(n_patches=n_patches , d_obs=d_obs , d_pos=d_pos , d_viz=d_viz)  # (B , n_viz , d_viz) -> (B , n_viz , d_obs)
        self.proprio_embedding = Vec2TokensEmbedding(d_token=d_obs , n_tokens=n_proprio , d_vec=d_proprio)      # (B , d_proprio) -> (B , n_proprio , d_obs)

        # Queries of width d_K attend over keys and values of width d_obs, and
        # the output comes back at width d_K, one row per query.
        self.attention = MultiHeadAttention(d_x_q=d_K , d_x_kv=d_obs , dim=d_K , n_heads=n_heads , qk_norm=qk_norm)
        self.z_norm = make_K_norm(name=norm , d_K=d_K)

        self.x_q_glob = nn.Parameter(torch.randn(1 , n_glob , d_K) * .02)  # (1 , n_glob , d_K): small random start, learned


    def forward(self , K: torch.Tensor , obs: dict , return_attn: bool = False) -> tuple[torch.Tensor , torch.Tensor , torch.Tensor | None]:
        """(predicted knowledge tokens K̂ , observation) -> (z_obs , z_glob , attention weights).

        Args:
            K: P's predicted knowledge tokens K̂, (B , n_K , d_K). Each one is a query.
            obs: one frame's observation, ``{"visual": (B , n_viz , d_viz) , "proprio": (B , d_proprio)}``,
                where "visual" is the encoder's raw patch tokens and n_viz = n_patches.
            return_attn: also return the attention weights, for the entropy
                diagnostic. Slower: the attention is then computed by hand
                instead of with F.scaled_dot_product_attention (blocks.py).

        Returns:
            z_obs: (B , n_K , d_K), perception token i read by knowledge token i.
            z_glob: (B , n_glob , d_K), read by the global queries.
            attn: (B , n_heads , n_K + n_glob , n_viz + n_proprio) softmax
                weights over the observation tokens, or None.
        """
        if K.ndim != 3:                                     # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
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

        return self.z_norm(z_obs) , self.z_norm(z_glob) , attn
