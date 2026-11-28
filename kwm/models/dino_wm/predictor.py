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
    """
    frame_idx = torch.arange(n_frames).repeat_interleave(n_patches)
    return (frame_idx[None, :] <= frame_idx[:, None]).float()


class FeedForward(nn.Module):
    """Pre-norm MLP block. ``net`` indices (0 LN, 1 Linear, 4 Linear) match the checkpoint."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    """Pre-norm multi-head self-attention with the frame-causal mask.

    Note the inner width: ``heads * dim_head`` = 16 * 64 = 1024, wider than the
    404-dim tokens. The original keeps lucidrains' default ``dim_head = 64``
    rather than splitting ``dim`` across heads.
    """

    def __init__(self, dim: int, mask: torch.Tensor, heads: int = 8, dim_head: int = 64, dropout: float = 0.0,
                 fused: bool = False):
        super().__init__()
        self.fused = fused
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()
        )
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # (b, n, h * d) -> (b, h, n, d)
        q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))

        if self.fused:
            # Same computation through PyTorch's fused kernel, which on GPU can
            # avoid materializing the (b, heads, n, n) attention matrix. Equal
            # to the path below up to float rounding (tests/test_dino_wm.py).
            p = self.dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask[:n, :n] != 0, dropout_p=p, scale=self.scale)
            return self.to_out(out.transpose(1, 2).reshape(b, n, -1))

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        # Slicing the mask to n tokens lets the same predictor run on fewer
        # than `history` frames, e.g. a rollout that starts from one frame.
        dots = dots.masked_fill(self.mask[:n, :n] == 0, float("-inf"))
        attn = self.dropout(self.attend(dots))

        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class Transformer(nn.Module):
    """``depth`` residual (attention, MLP) pairs, then a final LayerNorm."""

    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, mask: torch.Tensor, dropout: float = 0.0,
                 fused_attention: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(dim, mask, heads=heads, dim_head=dim_head, dropout=dropout, fused=fused_attention),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class ViTPredictor(nn.Module):
    """The DINO-WM predictor: learned positional embedding + frame-causal transformer.

    Push-T settings (conf/predictor/vit.yaml and train.py:243-265): n_patches 196,
    n_frames 3, dim 404, depth 6, heads 16, dim_head 64, mlp_dim 2048,
    dropout 0.1, emb_dropout 0. About 19M parameters (paper A.9).

    The positional embedding is a single learned table over all
    ``n_frames * n_patches`` positions, so it encodes both where a patch is in
    the image and which history slot its frame occupies. Because of that the
    released checkpoint only works with exactly 196 patches per frame.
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
        super().__init__()
        self.num_patches = num_patches
        self.num_frames = num_frames
        mask = frame_causal_mask(num_patches, num_frames)
        # torch.randn init, as in the original (no truncated-normal scaling).
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, mask, dropout, fused_attention)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, t * num_patches, dim) with t <= num_frames. Returns the same shape."""
        n = x.shape[1]
        if n > self.pos_embedding.shape[1]:
            raise ValueError(f"got {n} tokens, predictor holds at most {self.pos_embedding.shape[1]}")
        x = x + self.pos_embedding[:, :n]
        x = self.dropout(x)
        return self.transformer(x)
