"""DINO-WM's ViT predictor with a frame-causal attention mask.

Ported from gaoyuezhou/dino_wm@0a9492f, models/vit.py (MIT licence, see
LICENSE_DINO_WM in this folder), which itself adapts lucidrains/vit-pytorch.
Module and parameter names are kept identical to the original so that the
released checkpoint's weights load with ``load_state_dict(strict=True)``.

What the predictor sees
-----------------------
The input is a flat sequence of ``history * n_patches`` tokens: every patch
token of frame 0, then every patch token of frame 1, and so on. Each token is
a DINOv2 patch feature with the frame's proprio and action embeddings
concatenated onto it (see model.py), so the width is 384 + 10 + 10 = 404 for
Push-T.

The output has the same shape. Output tokens of frame t are trained to be the
input tokens of frame t + 1 (teacher forcing, shifted by one frame). That is
why the mask must be causal over *frames*: frame t's output may depend on
frames 0..t, never on t + 1, or the model could copy its own target.

Changes from the original, none of which change the maths:
- The mask is a registered (non-persistent) buffer instead of a plain tensor
  hard-coded to ``.to('cuda')``, so the module runs on CPU and moves with
  ``.to(device)``. Being non-persistent, it is not in the state dict, which
  matches the original (a plain attribute is not in the state dict either).
- The mask is passed in explicitly instead of through module-level globals.
- ``einops.rearrange`` is replaced by reshape/transpose so we need no extra
  dependency.

Shapes through one forward pass (Push-T, 3 frames of history)::

    x                       (b, 588, 404)    588 = 3 frames x 196 patches
    + pos_embedding         (1, 588, 404)    one learned vector per (frame, patch) position
    6 x [Attention + MLP]   (b, 588, 404)    residual blocks; attention masked frame-causally
    final LayerNorm         (b, 588, 404)
    reshape in model.py  -> (b, 3, 196, 404) output frame i = prediction of frame i + 1

How this compares with K-WM's prediction model P
-------------------------------------------------
This predictor plays the role P plays in K-WM: it moves the state forward one
step given an action. The differences are the point of the comparison
(docs/experiments/dino_wm_comparison.md):

- DINO-WM's state is *ordered* (a positional embedding per patch and frame);
  K-WM's K is an unordered set, so P must use attention **without**
  positional embeddings (kwm/modules/attention.py).
- DINO-WM is deterministic and averages over uncertain outcomes; K-WM's P
  also outputs slots Q and probabilities pi_hat so a rollout can branch.
- DINO-WM attends over 588 tokens per step; K-WM's P attends over N_k = 64,
  which is why K-WM can afford more candidate rollouts per plan.

The building blocks below (pre-norm attention, MLP, residuals) are the same
kind K-WM's P, C, F and D will be made of, so they are a good template.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def frame_causal_mask(n_patches: int, n_frames: int) -> torch.Tensor:
    """Block lower-triangular mask of shape (n_frames * n_patches,) * 2.

    Entry [i, j] is 1 when token i may attend to token j. Tokens of the same
    frame see each other fully (attention within a frame is bidirectional),
    and see every token of earlier frames. Same result as the original
    ``generate_mask_matrix``, without the leading (1, 1) batch and head dims.

    Example with 2 patches and 3 frames (rows = queries, columns = keys)::

        frame:  0 0 1 1 2 2
        0      [1 1 0 0 0 0]
        0      [1 1 0 0 0 0]
        1      [1 1 1 1 0 0]
        1      [1 1 1 1 0 0]
        2      [1 1 1 1 1 1]
        2      [1 1 1 1 1 1]
    """
    # The frame each flat token belongs to: [0]*P + [1]*P + ... + [F-1]*P.
    frame_idx = torch.arange(n_frames).repeat_interleave(n_patches)
    # Broadcast (1, N) against (N, 1): entry [i, j] is frame(j) <= frame(i),
    # i.e. key j is in the same frame as query i or an earlier one.
    return (frame_idx[None, :] <= frame_idx[:, None]).float()


class FeedForward(nn.Module):
    """Pre-norm MLP block. ``net`` indices (0 LN, 1 Linear, 4 Linear) match the checkpoint.

    LayerNorm -> Linear(dim, hidden) -> GELU -> Dropout -> Linear(hidden, dim) -> Dropout.
    Applied to each token independently; the residual add is done by ``Transformer``.

    Shapes: (b, n, dim) -> (b, n, dim).
    """

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        """Args: dim, the token width (404); hidden_dim, the MLP's inner width (2048); dropout rate."""
        super().__init__()
        # The order of layers matters: the checkpoint names weights by index,
        # e.g. "net.1.weight" and "net.4.weight". GELU and Dropout have no weights.
        self.net = nn.Sequential(
            nn.LayerNorm(dim),           # net.0: "pre-norm", normalize before the sublayer
            nn.Linear(dim, hidden_dim),  # net.1: 404 -> 2048 on Push-T
            nn.GELU(),                   # net.2
            nn.Dropout(dropout),         # net.3
            nn.Linear(hidden_dim, dim),  # net.4: 2048 -> 404
            nn.Dropout(dropout),         # net.5
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, n, dim) -> (b, n, dim). Each token goes through the MLP on its own; tokens do not mix here."""
        return self.net(x)  # nn.Sequential runs net.0, net.1, ... in order


class Attention(nn.Module):
    """Pre-norm multi-head self-attention with the frame-causal mask.

    Note the inner width: ``heads * dim_head`` = 16 * 64 = 1024, wider than the
    404-dim tokens. The original keeps lucidrains' default ``dim_head = 64``
    rather than splitting ``dim`` across heads.

    Args:
        dim: token width (404 on Push-T).
        mask: (N, N) 0/1 tensor from ``frame_causal_mask``, N = frames * patches.
        heads: number of attention heads.
        dim_head: width of each head's queries, keys and values.
        dropout: dropout on the attention weights and on the output projection.
        fused: use ``F.scaled_dot_product_attention`` instead of the explicit
            softmax. Same weights and same result up to rounding.

    Shapes: (b, n, dim) -> (b, n, dim), with n <= N.
    """

    def __init__(self, dim: int, mask: torch.Tensor, heads: int = 8, dim_head: int = 64, dropout: float = 0.0,
                 fused: bool = False):
        """Create the q/k/v projection, the output projection and store the mask (see the class docstring)."""
        super().__init__()
        self.fused = fused                  # which of the two forward paths to take
        inner_dim = dim_head * heads        # 1024 on Push-T
        # lucidrains skips the output projection only when it would be a no-op
        # (one head of exactly the token width). Never the case here.
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads                  # needed in forward to split the inner width into heads
        self.scale = dim_head**-0.5         # 1 / sqrt(d_head): keeps the dot products from growing with width
        self.norm = nn.LayerNorm(dim)       # pre-norm: normalize each token before attending
        self.attend = nn.Softmax(dim=-1)    # softmax over keys (the last axis)
        self.dropout = nn.Dropout(dropout)  # randomly zeroes attention weights while training
        # One Linear produces queries, keys and values together: dim -> 3 * inner_dim.
        # No bias, as in the original (the checkpoint has no to_qkv.bias).
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        # Mixes the heads' outputs and maps 1024 back to the 404-wide residual stream.
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()
        )
        # A buffer moves with .to(device) like a parameter but gets no gradient.
        # persistent=False keeps it out of the state dict, matching the checkpoint.
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Masked self-attention over the flat token sequence.

        Args:
            x: (b, n, dim), with n = frames * n_patches and frames <= history.

        Returns:
            (b, n, dim): for each token, a mix of the value vectors of the
            tokens it is allowed to see. The caller adds this to x (residual).
        """
        b, n, _ = x.shape                       # n = (frames given) * n_patches; can be fewer than `history` frames
        x = self.norm(x)                        # pre-norm
        # (b, n, 3 * h * d) split into three (b, n, h * d) tensors.
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # (b, n, h * d) -> (b, h, n, d)
        q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))

        if self.fused:                          # two equivalent implementations; the explicit one below is the default
            # Same computation through PyTorch's fused kernel, which on GPU can
            # avoid materializing the (b, heads, n, n) attention matrix. Equal
            # to the path below up to float rounding (tests/test_dino_wm.py).
            # Dropout on the attention weights only while training, as nn.Dropout does.
            p = self.dropout.p if self.training else 0.0
            # A boolean attn_mask means True = may attend, the same convention as our 0/1 mask.
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask[:n, :n] != 0, dropout_p=p, scale=self.scale)
            return self.to_out(out.transpose(1, 2).reshape(b, n, -1))

        # Attention scores: every query against every key, per head. (b, h, n, d) @ (b, h, d, n) -> (b, h, n, n).
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        # Slicing the mask to n tokens lets the same predictor run on fewer
        # than `history` frames, e.g. a rollout that starts from one frame.
        # A score of -inf becomes a weight of exactly 0 after the softmax, so
        # a token never attends to a later frame.
        dots = dots.masked_fill(self.mask[:n, :n] == 0, float("-inf"))
        attn = self.dropout(self.attend(dots))  # (b, h, n, n), each row sums to 1

        # Weighted sum of values, then merge heads: (b, h, n, d) -> (b, n, h, d) -> (b, n, h * d).
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)                 # project back to the token width: (b, n, dim)


class Transformer(nn.Module):
    """``depth`` residual (attention, MLP) pairs, then a final LayerNorm.

    Every layer gets the same mask (passed down from ``ViTPredictor``).
    Shapes: (b, n, dim) -> (b, n, dim).
    """

    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, mask: torch.Tensor, dropout: float = 0.0,
                 fused_attention: bool = False):
        """Stack ``depth`` (Attention, FeedForward) pairs that all share ``mask``; arguments as in those classes."""
        super().__init__()
        self.norm = nn.LayerNorm(dim)  # applied once after the last layer
        # layers[i] = [Attention, FeedForward]; the nested ModuleList gives the
        # checkpoint names "layers.<i>.0.*" (attention) and "layers.<i>.1.*" (MLP).
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(dim, mask, heads=heads, dim_head=dim_head, dropout=dropout, fused=fused_attention),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)  # depth = 6 layers, each with its own weights
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, n, dim) -> (b, n, dim), through every layer in order, then the final LayerNorm."""
        for attn, ff in self.layers:  # each item is the [Attention, FeedForward] pair of one layer
            # Residual connections: each sublayer adds a correction to x
            # instead of replacing it. K-WM's P uses the same idea at the level
            # of the whole step ("nothing changes" is the default update).
            x = attn(x) + x
            x = ff(x) + x             # then the per-token MLP, also residual
        return self.norm(x)           # final LayerNorm, as in lucidrains' ViT (its weights are "transformer.norm.*")


class ViTPredictor(nn.Module):
    """The DINO-WM predictor: learned positional embedding + frame-causal transformer.

    Push-T settings (conf/predictor/vit.yaml and train.py:243-265): n_patches 196,
    n_frames 3, dim 404, depth 6, heads 16, dim_head 64, mlp_dim 2048,
    dropout 0.1, emb_dropout 0. About 19M parameters (paper A.9).

    The positional embedding is a single learned table over all
    ``n_frames * n_patches`` positions, so it encodes both where a patch is in
    the image and which history slot its frame occupies. Because of that the
    released checkpoint only works with exactly 196 patches per frame.

    Args (keyword only):
        num_patches: patches per frame (196).
        num_frames: the most frames the predictor reads at once (history, 3).
        dim: token width (404).
        depth, heads, mlp_dim, dim_head: transformer sizes.
        dropout: inside attention and the MLP.
        emb_dropout: on the input after adding the positional embedding (0).
        fused_attention: see ``Attention``.

    Shapes:
        input  (b, t * num_patches, dim) with t <= num_frames, frames in time order
        output the same shape; output frame i predicts input frame i + 1
    """

    def __init__(
        self,
        *,
        num_patches: int,
        num_frames: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        fused_attention: bool = False,
    ):
        """Build the mask, the positional embedding table and the transformer (see the class docstring for the arguments)."""
        super().__init__()
        self.num_patches = num_patches          # 196
        self.num_frames = num_frames            # 3: also the size of the positional table in frames
        # Built once at full size (3 * 196 square); Attention slices it when fewer frames are given.
        mask = frame_causal_mask(num_patches, num_frames)
        # torch.randn init, as in the original (no truncated-normal scaling).
        # Shape (1, frames * patches, dim): the leading 1 broadcasts over the batch.
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)  # p = 0 on Push-T, so this is a no-op there
        # the 6 masked layers
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, mask, dropout, fused_attention)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, t * num_patches, dim) with t <= num_frames. Returns the same shape."""
        n = x.shape[1]                       # total tokens = frames given * patches
        if n > self.pos_embedding.shape[1]:  # more than history frames: no position vectors left for them
            raise ValueError(f"got {n} tokens, predictor holds at most {self.pos_embedding.shape[1]}")
        # With t < num_frames frames, the first t frames' position vectors are used.
        # So a one-frame rollout start is "history slot 0", the second step slots 0-1, etc.
        x = x + self.pos_embedding[:, :n]
        x = self.dropout(x)                  # emb_dropout (0 on Push-T)
        return self.transformer(x)           # (b, n, dim)
