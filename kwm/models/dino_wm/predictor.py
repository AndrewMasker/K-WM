"""DINO-WM's ViT predictor with a frame-causal attention mask (paper and checkpoint parity).

Ported from gaoyuezhou/dino_wm@0a9492f, models/vit.py (MIT licence, see
LICENSE_DINO_WM in this folder), which itself adapts lucidrains/vit-pytorch.
The entire ViT architecture and its module/parameter names exist for DINO-WM
parity so that the released checkpoint's weights load with
``load_state_dict(strict=True)``. Nothing in this file is part of the
framework contract or the belief-planning interface.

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
- Math-preserving speedups added by this repo: ``sdpa`` and ``flex`` attention
  backends (alongside the reference ``explicit`` path), ``forward_last``
  (final-layer query trim), ``forward_cached`` (prefix KV cache for
  ``DinoWM.rollout``), and in-place ``compile_transformer``.

Shapes through one forward pass (Push-T, 3 frames of history)::

    x                       (b, 588, 404)    588 = 3 frames x 196 patches
    + pos_embedding         (1, 588, 404)    one learned vector per (frame, patch) position
    6 x [Attention + MLP]   (b, 588, 404)    residual blocks; attention masked frame-causally
    final LayerNorm         (b, 588, 404)
    reshape in model.py  -> (b, 3, 196, 404) output frame i = prediction of frame i + 1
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


ATTENTION_MODES = ("explicit", "sdpa", "flex")


def _build_frame_causal_block_mask(num_patches: int, n_tokens: int, device: torch.device):
    """Build a FlexAttention ``BlockMask`` for frame-causal attention over ``n_tokens`` tokens.

    Cached by ``ViTPredictor`` once per ``(device, n_tokens)`` outside the
    compiled graph, so all layers share one sparse block mask and ``torch.compile``
    can fuse ``flex_attention`` into a single Triton kernel that skips masked
    future-frame blocks completely.
    """
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(_b, _h, q_idx, kv_idx):
        return (q_idx // num_patches) >= (kv_idx // num_patches)

    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=n_tokens, KV_LEN=n_tokens, device=device)


class Attention(nn.Module):
    """Pre-norm multi-head self-attention with the frame-causal mask.

    Note the inner width: ``heads * dim_head`` = 16 * 64 = 1024, wider than the
    404-dim tokens. The original keeps lucidrains' default ``dim_head = 64``
    rather than splitting ``dim`` across heads.

    Args:
        dim: token width (404 on Push-T).
        mask: (N, N) 0/1 tensor from ``frame_causal_mask``, N = frames * patches.
        num_patches: patches per frame (196); used for the 1-frame unmasked fast path.
        heads: number of attention heads.
        dim_head: width of each head's queries, keys and values.
        dropout: dropout on the attention weights and on the output projection.
        attention: ``"explicit"`` (reference softmax), ``"sdpa"``
            (``F.scaled_dot_product_attention``), or ``"flex"``
            (``torch.nn.attention.flex_attention`` with a block-causal mask).
            All three share identical weights and outputs up to float rounding.

    Shapes: (b, n, dim) -> (b, n, dim), with n <= N.
    """

    def __init__(self, dim: int, mask: torch.Tensor, num_patches: int, heads: int = 8, dim_head: int = 64,
                 dropout: float = 0.0, attention: str = "sdpa"):
        """Create the q/k/v projection, the output projection and store the mask (see the class docstring)."""
        super().__init__()
        if attention not in ATTENTION_MODES:
            raise ValueError(f"attention must be one of {ATTENTION_MODES}; got {attention!r}")
        self.attention = attention          # "explicit" | "sdpa" | "flex"
        self.num_patches = num_patches      # patches per frame: n <= num_patches is 1 bidirectional frame
        self.dim_head = dim_head            # FlexAttention's compiled kernel requires dim_head >= 16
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
        # Buffers move with .to(device) like parameters but get no gradient.
        # persistent=False keeps them out of the state dict, matching the checkpoint.
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("mask_bool", mask != 0, persistent=False)  # precomputed bool mask for SDPA

    def forward(
        self,
        x: torch.Tensor,
        block_mask=None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        last_only: bool = False,
        return_kv: bool = False,
    ):
        """Masked self-attention over the flat token sequence.

        Args:
            x: (b, n, dim), with n = frames * n_patches and frames <= history.
            block_mask: optional FlexAttention ``BlockMask`` for ``n`` tokens,
                built and cached by ``ViTPredictor`` when ``attention == "flex"``.
            kv_cache: optional ``(k_prev, v_prev)`` from earlier prefix frames
                in the same rollout; ``x`` then holds only the newest frame.
            last_only: if True and ``n > num_patches``, project K/V for all
                ``n`` tokens but Q and ``to_out`` only for the last frame
                (used on the final Transformer layer during rollouts).
            return_kv: if True, return ``(out, (k, v))`` for the rollout cache.

        Returns:
            ``(b, q_len, dim)`` (or ``(out, (k, v))`` when ``return_kv=True``),
            where ``q_len`` is ``num_patches`` if ``last_only`` else ``n``.
        """
        b, n, _ = x.shape                       # n = (frames given) * n_patches; can be fewer than `history` frames
        if kv_cache is not None and n > self.num_patches:
            raise ValueError(f"kv_cache expects 1 new frame ({self.num_patches} tokens), got {n}")
        x = self.norm(x)                        # pre-norm
        inner_dim = self.heads * self.dim_head  # 1024 on Push-T

        if last_only and n > self.num_patches:
            # Final layer of a multi-frame rollout: K/V still cover all n tokens so the
            # last frame sees earlier frames, while Q skips the discarded prefix frames.
            w = self.to_qkv.weight                              # (3 * inner_dim, dim), no bias
            q_len = self.num_patches
            q = F.linear(x[:, -q_len:], w[:inner_dim])          # (b, P, h * d)
            k, v = F.linear(x, w[inner_dim:]).chunk(2, dim=-1)  # each (b, n, h * d)
            q = q.reshape(b, q_len, self.heads, -1).transpose(1, 2)
            k = k.reshape(b, n, self.heads, -1).transpose(1, 2)
            v = v.reshape(b, n, self.heads, -1).transpose(1, 2)
            # Last frame attends to every token in frames 0..t-1 -> no mask needed (pure FlashAttention-2).
            unmasked = True
        else:
            q_len = n
            # (b, n, 3 * h * d) split into three (b, n, h * d) tensors.
            q, k, v = self.to_qkv(x).chunk(3, dim=-1)
            # (b, n, h * d) -> (b, h, n, d)
            q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))
            if kv_cache is not None:                            # append new frame's K/V onto cached prefix frames
                k_prev, v_prev = kv_cache
                k = torch.cat([k_prev, k], dim=2)               # (b, h, n_prev + n, d)
                v = torch.cat([v_prev, v], dim=2)               # (b, h, n_prev + n, d)
            # Single-frame inputs (step 1 or incremental KV steps) need no mask:
            # all queries belong to the newest frame and see every key in k.
            unmasked = n <= self.num_patches

        if self.attention != "explicit":        # "sdpa" or "flex": same weights and outputs up to float rounding
            p = self.dropout.p if self.training else 0.0
            # FlexAttention skips masked future-frame blocks via a Triton kernel when compiled,
            # but does not support attention dropout, tiny head_dim < 16 (unit tests), or CPU
            # backward; fall back to SDPA in those cases, and always use unmasked SDPA when unmasked.
            use_flex = (
                self.attention == "flex"
                and not unmasked
                and p == 0.0
                and self.dim_head >= 16
                and block_mask is not None
                and not (q.device.type == "cpu" and q.requires_grad)
            )
            if use_flex:
                from torch.nn.attention.flex_attention import flex_attention

                out = flex_attention(q, k, v, block_mask=block_mask, scale=self.scale)
            else:
                attn_mask = None if unmasked else self.mask_bool[:n, :n]
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p, scale=self.scale)
            out = self.to_out(out.transpose(1, 2).reshape(b, q_len, -1))
        else:
            # Explicit reference path (checked line by line against DINO-WM's vit.py):
            # Attention scores: every query against every key, per head. (b, h, q_len, d) @ (b, h, d, k_len).
            dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            if not unmasked:
                # A score of -inf becomes a weight of exactly 0 after softmax, so a token never sees a later frame.
                dots = dots.masked_fill(self.mask[:n, :n] == 0, float("-inf"))
            attn = self.dropout(self.attend(dots))              # (b, h, q_len, k_len), each row sums to 1
            # Weighted sum of values, then merge heads: (b, h, q_len, d) -> (b, q_len, h * d).
            out = self.to_out(torch.matmul(attn, v).transpose(1, 2).reshape(b, q_len, -1))

        if return_kv:
            return out, (k, v)
        return out


class Transformer(nn.Module):
    """``depth`` residual (attention, MLP) pairs, then a final LayerNorm.

    Every layer gets the same mask (passed down from ``ViTPredictor``).
    Shapes: (b, n, dim) -> (b, n, dim) (or ``(b, num_patches, dim)`` with ``last_only=True``).
    """

    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, mlp_dim: int, mask: torch.Tensor,
                 num_patches: int, dropout: float = 0.0, attention: str = "sdpa"):
        """Stack ``depth`` (Attention, FeedForward) pairs that all share ``mask``; arguments as in those classes."""
        super().__init__()
        self.num_patches = num_patches  # tokens per frame, for last_only slicing on the final layer
        self.norm = nn.LayerNorm(dim)   # applied once after the last layer
        # layers[i] = [Attention, FeedForward]; the nested ModuleList gives the
        # checkpoint names "layers.<i>.0.*" (attention) and "layers.<i>.1.*" (MLP).
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(dim, mask, num_patches, heads=heads, dim_head=dim_head, dropout=dropout,
                                  attention=attention),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)   # depth = 6 layers, each with its own weights
            ]
        )

    def set_attention(self, attention: str) -> None:
        """Switch every attention layer's backend (``"explicit" | "sdpa" | "flex"``)."""
        if attention not in ATTENTION_MODES:
            raise ValueError(f"attention must be one of {ATTENTION_MODES}; got {attention!r}")
        for attn, _ in self.layers:
            attn.attention = attention

    def forward(
        self,
        x: torch.Tensor,
        block_mask=None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        last_only: bool = False,
        return_kv: bool = False,
    ):
        """Run all ``depth`` layers + final LayerNorm; optionally read/write ``kv_cache`` or trim the final layer."""
        n_layers = len(self.layers)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if return_kv else None
        for i, (attn, ff) in enumerate(self.layers):
            layer_kv = None if kv_cache is None else kv_cache[i]
            # Only the final layer can drop prefix frames: earlier layers must keep them for layer i + 1's K/V.
            trim = last_only and i == n_layers - 1 and x.shape[1] > self.num_patches
            out = attn(x, block_mask=block_mask, kv_cache=layer_kv, last_only=trim, return_kv=return_kv)
            if return_kv:
                attn_out, kv = out
                new_kv.append(kv)
            else:
                attn_out = out
            # Residual add (slicing x to the last frame when trimmed), then the per-token MLP.
            x = attn_out + (x[:, -self.num_patches :] if trim else x)
            x = ff(x) + x
        x = self.norm(x)                # final LayerNorm, as in lucidrains' ViT (its weights are "transformer.norm.*")
        if return_kv:
            return x, new_kv
        return x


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
        attention: ``"explicit" | "sdpa" | "flex"`` (see ``Attention``).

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
        attention: str = "sdpa",
    ):
        """Build the mask, the positional embedding table and the transformer (see the class docstring for the arguments)."""
        super().__init__()
        self.num_patches = num_patches          # 196
        self.num_frames = num_frames            # 3: also the size of the positional table in frames
        self.dim_head = dim_head                # kept for checking FlexAttention compatibility
        self._attention = attention             # active attention backend across all layers
        self._compiled = False                  # set True by compile_transformer()
        self._block_masks: dict[tuple[str, int], object] = {}  # cached FlexAttention BlockMasks per (device, n)
        # Built once at full size (3 * 196 square); Attention slices it when fewer frames are given.
        mask = frame_causal_mask(num_patches, num_frames)
        # torch.randn init, as in the original (no truncated-normal scaling).
        # Shape (1, frames * patches, dim): the leading 1 broadcasts over the batch.
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)  # p = 0 on Push-T, so this is a no-op there
        # the 6 masked layers
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, mask, num_patches, dropout, attention)

    def set_attention(self, attention: str) -> None:
        """Switch the attention backend (``"explicit" | "sdpa" | "flex"``) without altering weights."""
        self.transformer.set_attention(attention)
        self._attention = attention

    def compile_transformer(self, mode: str = "default") -> None:
        """Compile ``self.transformer`` in-place so checkpoint ``state_dict`` keys stay unchanged."""
        # In-place Module.compile() compiles forward without wrapping in OptimizedModule,
        # so state_dict() never gains "_orig_mod." prefixes and checkpoints remain portable.
        self.transformer.compile(mode=mode)
        self._compiled = True

    def _get_block_mask(self, n: int, device: torch.device):
        """Cached FlexAttention ``BlockMask`` for ``n`` tokens on ``device``, or None when not needed."""
        if self._attention != "flex" or self.dim_head < 16 or n <= self.num_patches:
            return None                         # 1 frame uses unmasked FlashAttention-2 directly
        key = (str(device), n)
        if key not in self._block_masks:        # built at most once per (device, frame count): 2 masks for Push-T
            self._block_masks[key] = _build_frame_causal_block_mask(self.num_patches, n, device)
        return self._block_masks[key]

    def _run_transformer(self, x: torch.Tensor, **kwargs):
        """Mark CUDA Graph step boundary when compiled, then run ``self.transformer``."""
        if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            # Safe under compile_mode="reduce-overhead" (CUDA Graphs) across rollout()'s 5-step loop.
            torch.compiler.cudagraph_mark_step_begin()
        return self.transformer(x, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, t * num_patches, dim) with t <= num_frames. Returns the same shape."""
        n = x.shape[1]                       # total tokens = frames given * patches
        if n > self.pos_embedding.shape[1]:  # more than history frames: no position vectors left for them
            raise ValueError(f"got {n} tokens, predictor holds at most {self.pos_embedding.shape[1]}")
        # Built outside the compiled transformer so Dynamo never traces create_block_mask().
        block_mask = self._get_block_mask(n, x.device)
        # With t < num_frames frames, the first t frames' position vectors are used.
        # So a one-frame rollout start is "history slot 0", the second step slots 0-1, etc.
        x = x + self.pos_embedding[:, :n]
        x = self.dropout(x)                  # emb_dropout (0 on Push-T)
        return self._run_transformer(x, block_mask=block_mask)  # (b, n, dim)

    def forward_last(self, x: torch.Tensor) -> torch.Tensor:
        """Like ``forward``, but returns only the last frame ``(b, num_patches, dim)`` by trimming the final layer."""
        n = x.shape[1]
        if n > self.pos_embedding.shape[1]:
            raise ValueError(f"got {n} tokens, predictor holds at most {self.pos_embedding.shape[1]}")
        block_mask = self._get_block_mask(n, x.device)
        x = self.dropout(x + self.pos_embedding[:, :n])
        return self._run_transformer(x, block_mask=block_mask, last_only=True)

    def forward_cached(
        self,
        x: torch.Tensor,
        frame_offset: int = 0,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_kv: bool = True,
    ):
        """Run prefix/incremental rollout step starting at ``frame_offset``, returning the last frame (+ optional KV cache).

        Because earlier frames stay in the exact same ``pos_embedding`` slots
        while the rollout grows from 1 to ``history`` frames (and attention is
        frame-causal), their per-layer K/V tensors never change and can be
        reused across steps 1..``history``.
        """
        n = x.shape[1]
        start = frame_offset * self.num_patches
        end = start + n
        if end > self.pos_embedding.shape[1]:
            raise ValueError(f"tokens {start}:{end} exceed predictor history ({self.pos_embedding.shape[1]})")
        # Multi-frame prefill (e.g. starting rollout from 2 frames) needs the frame-causal mask;
        # single-frame steps (prefill 1 frame or incremental KV steps) are unmasked.
        block_mask = None if (kv_cache is not None or n <= self.num_patches) else self._get_block_mask(n, x.device)
        x = self.dropout(x + self.pos_embedding[:, start:end])
        return self._run_transformer(x, block_mask=block_mask, kv_cache=kv_cache,
                                     last_only=(n > self.num_patches), return_kv=return_kv)
