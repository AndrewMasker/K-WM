"""Shared pose-probe primitives, scoring helpers, and the visual-patch pose probe.

Used by both ``suite=diagnostics`` (kwm/suites/diagnostics.py, which probes
K-WM's latent knowledge state ``K``) and ``suite=rollout``
(kwm/suites/rollout.py, which evaluates any patch-predicting world model —
DINO-WM, K-WM-Patch, etc. — in one shared DINOv2 patch space).

What lives here
---------------
1. **Data & visual-target helpers:** ``load_pusht_trajs``,
   ``sample_rollout_starts``, ``apply_visual_target``, and
   ``resolve_model_visual_space`` (checks a model's decoded visual patch space
   against ``viz_target_layernorm`` and fails loudly on non-invertible
   mismatches).
2. **Pose targets & scoring:** ``pack_pose_targets``, ``r2_score``,
   ``score_pos_predictions`` (board pixels), and ``score_angle_predictions``
   (wrapped degrees).
3. **Closed-form ridge regression:** ``RidgeModel`` and ``fit_ridge`` (used by
   K-WM's pooled ridge probe in ``suite=diagnostics``).
4. **Shared visual-patch pose probe:** ``PatchPoseTransformer`` and
   ``fit_patch_pose_transformer``. A compact pre-norm cross-attention
   transformer decoder with 3 learned pose queries (pusher xy, T-block xy,
   T-block cos/sin) attending over 2D sin-cos positioned DINOv2 patch grids
   ``(N, P, D_v)``. Fit purely on *real* training-split DINOv2 patches so
   multiple world models are scored with the exact same frozen estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from kwm.config.schema import PushTDataConfig
from kwm.data.datasets import PushTTrajectories
from kwm.train import derive_seed


# ------------------------------------------------ data & rollout helpers


def load_pusht_trajs(data_cfg: Any, split: str, n_episodes: int) -> PushTTrajectories:
    """Load up to ``n_episodes`` trajectories from ``data_cfg.root/<split>``."""
    resolved = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(PushTDataConfig), OmegaConf.to_container(data_cfg, resolve=True))
    )
    cache = resolved.cache if resolved.use_cache else None
    cap = n_episodes if resolved.n_episodes is None else min(n_episodes, resolved.n_episodes)
    return PushTTrajectories(Path(resolved.root) / split, cache_dir=cache, n_episodes=cap)


def sample_rollout_starts(ep_len: int, horizon: int, n_starts: int) -> list[int]:
    """Choose up to ``n_starts`` evenly spaced start frames in an episode of length ``ep_len``."""
    max_start = ep_len - 2                                        # at least 1 open-loop step must fit
    if max_start < 0:
        return []
    full_end = ep_len - 1 - horizon                               # latest start that fits a full H-step rollout
    hi = full_end if full_end >= n_starts - 1 else max_start
    pts = np.linspace(0, max(hi, 0), min(n_starts, max_start + 1), dtype=int)
    return sorted({int(p) for p in pts})


def apply_visual_target(visual: torch.Tensor, layernorm: bool) -> torch.Tensor:
    """Map raw visual patch tokens ``(..., D_v)`` into the target space (parameter-free LayerNorm or identity)."""
    if layernorm:
        return F.layer_norm(visual, visual.shape[-1:])            # per token, mean 0 and variance 1 (no learned affine)
    return visual


def resolve_model_visual_space(model: Any, target_layernorm: bool) -> tuple[str, bool]:
    """Check whether ``model``'s decoded visual patches can be evaluated in ``target_layernorm`` space.

    Inspects ``model.cfg.decoder.viz_target_layernorm`` when present (e.g.
    ``KWMPatch``). Models without that flag (e.g. ``DinoWM``) natively output
    raw DINOv2 patches.

    Returns:
        ``(model_visual_space, apply_post_layernorm)`` where
        ``model_visual_space`` is ``"layernorm"`` or ``"raw"``, and
        ``apply_post_layernorm`` is True when raw-space outputs need
        parameter-free ``F.layer_norm`` to enter the shared ``layernorm`` space.

    Raises:
        ValueError: if the model decodes LayerNorm'd visual patches
            (``decoder.viz_target_layernorm=True``) while
            ``target_layernorm=False``, because LayerNorm discards each patch's
            mean and variance and cannot be inverted back to raw DINOv2 space.
    """
    cfg = getattr(model, "cfg", None)
    decoder_cfg = getattr(cfg, "decoder", None)
    model_ln = getattr(decoder_cfg, "viz_target_layernorm", None)
    if model_ln is True:                                          # model already decodes in LayerNorm target space
        if not target_layernorm:                                  # LayerNorm cannot be inverted to raw DINOv2 features
            raise ValueError(
                "model decodes LayerNorm'd visual patches (model.decoder.viz_target_layernorm=true), "
                "which cannot be inverted to raw DINOv2 space (suite.viz_target_layernorm=false); "
                "re-run with suite.viz_target_layernorm=true"
            )
        return "layernorm", False                                 # already in target space: do not double-normalize
    return "raw", bool(target_layernorm)                          # raw DINOv2 patches; apply LayerNorm iff requested


# ------------------------------------------------- pose targets & scoring


def pack_pose_targets(states: np.ndarray) -> np.ndarray:
    """Pack raw Push-T states ``(N, 7)`` into ``(N, 3, 2)`` for ``[pusher_xy, block_xy, (cos, sin)]``."""
    ang = np.stack([np.cos(states[:, 4]), np.sin(states[:, 4])], axis=-1)
    return np.stack([states[:, 0:2], states[:, 2:4], ang], axis=1).astype(np.float32)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2 across all target coordinates."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def score_pos_predictions(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Score 2D position predictions in board pixels (Euclidean RMSE, MAE, error std, and R^2)."""
    dist = np.linalg.norm(y_pred - y_true, axis=-1)               # Euclidean pixel error per state
    return {
        "rmse_px": float(np.sqrt(np.mean(dist ** 2))),
        "mae_px": float(np.mean(dist)),
        "std_px": float(np.std(dist)),
        "r2": r2_score(y_true, y_pred),
    }


def score_angle_predictions(y_pred: np.ndarray, angles: np.ndarray) -> dict[str, float]:
    """Score (cos, sin) orientation predictions with wrapped angular error in degrees."""
    y_true = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float64)
    pred_ang = np.arctan2(y_pred[:, 1], y_pred[:, 0])
    # Shortest signed angular difference on [-pi, pi], converted to degrees.
    diff_rad = np.arctan2(np.sin(pred_ang - angles), np.cos(pred_ang - angles))
    diff_deg = np.abs(np.degrees(diff_rad))
    return {
        "mae_deg": float(np.mean(diff_deg)),
        "rmse_deg": float(np.sqrt(np.mean(diff_deg ** 2))),
        "std_deg": float(np.std(diff_deg)),
        "r2_cos_sin": r2_score(y_true, y_pred),
    }


# ---------------------------------------------------- closed-form ridge


@dataclass
class RidgeModel:
    """Closed-form centered ridge regression model (unpenalized intercept, single global RMS scale)."""

    mu: np.ndarray     # (F,) feature mean
    scale: float       # global RMS feature scale (keeps ridge dimensionless without amplifying dead dims)
    W: np.ndarray      # (F, D_y) weights
    y_mu: np.ndarray   # (D_y,) target mean

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for features ``X (N, F) -> (N, D_y)``."""
        return ((X.astype(np.float64) - self.mu) / self.scale) @ self.W + self.y_mu


def fit_ridge(X: np.ndarray, Y: np.ndarray, ridge: float) -> RidgeModel:
    """Fit centered ridge regression via primal (F <= N) or dual (N < F) linear solve.

    Scaling by one global RMS factor keeps ``ridge`` dimensionless across
    representation norms while letting L2 regularization suppress low-variance
    or collapsed dimensions instead of amplifying them on validation.
    """
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    mu = X64.mean(axis=0)
    Xc = X64 - mu
    scale = max(float(np.sqrt(np.mean(Xc ** 2))), 1e-6)
    Z = Xc / scale                                                # (N, F)
    y_mu = Y64.mean(axis=0)
    Yc = Y64 - y_mu                                               # (N, D_y)
    n, f = Z.shape
    if f <= n:                                                    # primal form: solve (F, F) system
        A = Z.T @ Z + ridge * np.eye(f)
        W = np.linalg.solve(A, Z.T @ Yc)
    else:                                                         # dual form (Woodbury): solve (N, N) system
        A = Z @ Z.T + ridge * np.eye(n)
        W = Z.T @ np.linalg.solve(A, Yc)
    return RidgeModel(mu=mu, scale=scale, W=W, y_mu=y_mu)


# --------------------------------------- transformer visual-patch probe


def _make_2d_sincos(n_patches: int, dim: int = 64) -> torch.Tensor:
    """Fixed 2D sin-cos position codes ``(P, dim)`` for a square ``G x G`` patch grid in row-major order.

    Frequencies span ``pi / 2`` (monotonic across ``[-1, 1]``) to ``4 * pi``
    (below Nyquist on 14 x 14 grids), matching ``kwm/models/kwm_core/blocks.py``.
    Raises ``ValueError`` if ``n_patches`` is not a positive square number or
    ``dim`` is not positive and divisible by 4.
    """
    side = math.isqrt(n_patches)
    if n_patches < 1 or side * side != n_patches:
        raise ValueError(f"visual patch count must be a positive square grid (G * G); got {n_patches}")
    if dim <= 0 or dim % 4 != 0:
        raise ValueError(f"positional code dim must be positive and divisible by 4; got {dim}")
    coords = torch.linspace(-1.0, 1.0, side)                                        # [-1, 1] along each grid axis
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")                          # row -> y, col -> x
    gx = gx.reshape(-1, 1)                                                          # (P, 1)
    gy = gy.reshape(-1, 1)                                                          # (P, 1)
    freqs = (math.pi / 2.0) * (2.0 ** torch.linspace(0.0, 3.0, dim // 4))           # (dim // 4,)
    x_emb = torch.cat([torch.sin(gx * freqs), torch.cos(gx * freqs)], dim=-1)       # (P, dim // 2)
    y_emb = torch.cat([torch.sin(gy * freqs), torch.cos(gy * freqs)], dim=-1)       # (P, dim // 2)
    return torch.cat([x_emb, y_emb], dim=-1)                                        # (P, dim)


class _PoseDecoderBlock(nn.Module):
    """One pre-norm transformer decoder layer: query self-attention -> patch cross-attention -> GELU MLP."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        """Build the attention projections, norms, and feed-forward MLP."""
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm_sa = nn.LayerNorm(d_model)
        self.norm_ca = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model, bias=False)                   # (B, 3, d) -> Q, K, V
        self.sa_out = nn.Linear(d_model, d_model, bias=False)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)                         # (B, 3, d) -> Q
        self.ca_kv = nn.Linear(d_model, 2 * d_model, bias=False)                    # (B, P, d) -> K, V
        self.ca_out = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """Update pose queries ``q (B, 3, D)`` using query self-attention and cross-attention into ``kv (B, P, D)``."""
        b, t, d = q.shape
        drop_p = self.dropout if self.training else 0.0

        # 1. Query self-attention (3 x 3): lets q_angle communicate with q_block and q_pusher.
        qkv = self.sa_qkv(self.norm_sa(q)).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], dropout_p=drop_p)
        q = q + self.sa_out(sa.transpose(1, 2).reshape(b, t, d))

        # 2. Patch cross-attention (3 x P): each pose query reads positioned visual patches.
        cq = self.ca_q(self.norm_ca(q)).reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        ckv = self.ca_kv(self.norm_kv(kv)).reshape(b, kv.shape[1], 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ca = F.scaled_dot_product_attention(cq, ckv[0], ckv[1], dropout_p=drop_p)
        q = q + self.ca_out(ca.transpose(1, 2).reshape(b, t, d))

        # 3. Pointwise GELU MLP.
        return q + self.mlp(self.norm_mlp(q))


class PatchPoseTransformer(nn.Module):
    """Small pre-norm cross-attention transformer probe over DINOv2 visual patch grids ``(B, P, D_v)``.

    Projects each visual patch token to ``d_model`` and adds a fixed 2D sin-cos
    patch position code, then runs ``depth`` transformer decoder layers on 3
    learned pose query tokens (``0 = pusher (x, y)``, ``1 = T-block (x, y)``,
    ``2 = T-block (cos, sin)``). Because query cross-attention is ``O(3 * P)``
    with nonlinear GELU MLPs and query self-attention between layers, it
    captures nonlinear spatial and 360-degree orientation cues from DINOv2
    patches while remaining compact and fast to train on CPU or GPU.
    """

    def __init__(
        self, n_patches: int, visual_dim: int, d_model: int, depth: int, n_heads: int,
        x_scale: float, y_mu: np.ndarray, y_std: np.ndarray, dropout: float = 0.05,
    ) -> None:
        """Build the patch projection, 2D sin-cos grid, decoder stack, and per-target linear heads."""
        super().__init__()
        if d_model < 4 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be >= 4 and divisible by n_heads ({n_heads})")
        if depth < 1:
            raise ValueError(f"depth must be >= 1; got {depth}")
        self.n_patches = n_patches
        self.visual_dim = visual_dim
        self.d_model = d_model
        self.depth = depth
        self.n_heads = n_heads
        self.register_buffer("x_scale", torch.tensor(float(x_scale), dtype=torch.float32))
        self.register_buffer("y_mu", torch.as_tensor(y_mu, dtype=torch.float32))    # (3, 2)
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))  # (3, 2)
        pos_dim = 64                                                                # 16 log-spaced 2D frequency bands
        self.register_buffer("pos_2d", _make_2d_sincos(n_patches, pos_dim))         # (P, 64)
        self.patch_proj = nn.Linear(visual_dim, d_model, bias=False)
        self.pos_proj = nn.Linear(pos_dim, d_model, bias=False)
        self.queries = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)              # 3 learned pose queries
        self.blocks = nn.ModuleList([_PoseDecoderBlock(d_model, n_heads, dropout=dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_model)
        # Zero-init readout starts predictions at the standardized training target mean.
        self.W_out = nn.Parameter(torch.zeros(3, d_model, 2))
        self.b_out = nn.Parameter(torch.zeros(3, 2))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """``patches (B, P, D_v)`` -> standardized pose predictions ``(B, 3, 2)``."""
        x_norm = patches / self.x_scale                                             # fixed global training RMS scale
        kv = self.patch_proj(x_norm) + self.pos_proj(self.pos_2d).unsqueeze(0)      # (B, P, d_model)
        q = self.queries.expand(patches.shape[0], -1, -1)                           # (B, 3, d_model)
        for block in self.blocks:
            q = block(q, kv)
        q = self.out_norm(q)                                                        # (B, 3, d_model)
        return torch.einsum("btd,tdo->bto", q, self.W_out) + self.b_out             # (B, 3, 2)

    @torch.inference_mode()
    def predict(self, patches: np.ndarray | torch.Tensor, device: torch.device, batch_size: int = 512) -> np.ndarray:
        """Predict unnormalized targets ``(N, 3, 2)`` as float64 numpy (px for pusher/block, (cos, sin) for angle)."""
        if isinstance(patches, np.ndarray):
            x_t = torch.from_numpy(np.ascontiguousarray(patches, dtype=np.float32))
        else:
            x_t = patches.detach().float().cpu()
        preds: list[np.ndarray] = []
        # Disable any outer bf16 autocast (kwm/eval.py) so probe outputs stay fp32 and consistent across devices.
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, x_t.shape[0], batch_size):
                xb = x_t[start : start + batch_size].to(device)
                pb = self.forward(xb) * self.y_std + self.y_mu                      # invert target standardization
                preds.append(pb.float().cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float64)


def fit_patch_pose_transformer(
    patches_train: torch.Tensor | np.ndarray,
    states_train: np.ndarray,
    d_model: int,
    depth: int,
    n_heads: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> PatchPoseTransformer:
    """Fit the shared frozen ``PatchPoseTransformer`` in fp32 on real training-split DINOv2 patch tokens."""
    if isinstance(patches_train, np.ndarray):
        x_tr = torch.from_numpy(np.ascontiguousarray(patches_train, dtype=np.float32))
    else:
        x_tr = patches_train.detach().float().contiguous().cpu()
    if x_tr.ndim != 3:
        raise ValueError(f"expected 3D patches_train (N, P, D_v), got shape {tuple(x_tr.shape)}")
    n, n_patches, visual_dim = x_tr.shape
    if n < 1:
        raise ValueError("patches_train must contain at least 1 frame")

    y_tr = pack_pose_targets(states_train)                                          # (N, 3, 2)
    x_scale = max(float(torch.sqrt((x_tr.double() ** 2).mean()).item()), 1e-6)      # single global RMS scale
    y_mu = y_tr.mean(axis=0)                                                        # (3, 2)
    y_std = np.maximum(y_tr.std(axis=0), 1e-6)                                      # (3, 2): never divide by zero
    y_norm = (y_tr - y_mu) / y_std                                                  # standardized targets (N, 3, 2)

    # Exit inference_mode and disable any outer bf16 autocast (kwm/eval.py) before creating parameters or running
    # backward(): running probe autograd and AdamW inside CUDA bf16 autocast can destabilize convergence.
    probe_seed = derive_seed(seed, "patch_pose_transformer")
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autocast(device_type=device.type, enabled=False),
        torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
    ):
        torch.manual_seed(probe_seed)                                               # deterministic init & dropout
        gen = torch.Generator().manual_seed(probe_seed)
        probe = PatchPoseTransformer(
            n_patches, visual_dim, d_model=d_model, depth=depth, n_heads=n_heads,
            x_scale=x_scale, y_mu=y_mu, y_std=y_std,
        ).to(device)
        probe.train()
        y_dev = torch.from_numpy(y_norm).to(device)
        batch_size = min(128, n)
        # Keep training patches on device when reasonable (~1 GB cap); otherwise stream minibatches from CPU.
        keep_on_device = (x_tr.numel() * 4) <= 1_000_000_000
        x_src = x_tr.to(device) if keep_on_device else x_tr

        base_lr = 3e-3
        decay_params = [p for name, p in probe.named_parameters() if p.ndim >= 2 and "norm" not in name]
        no_decay_params = [p for name, p in probe.named_parameters() if p.ndim < 2 or "norm" in name]
        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 1e-2},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
        )
        for step in range(steps):
            frac = step / max(steps - 1, 1)
            lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))   # cosine decay down to 5%
            for group in opt.param_groups:
                group["lr"] = lr
            if batch_size < n:
                idx = torch.randint(0, n, (batch_size,), generator=gen)
                xb = x_src[idx.to(device)] if keep_on_device else x_src[idx].to(device)
                yb = y_dev[idx.to(device)]
            else:
                xb = x_src if keep_on_device else x_src.to(device)
                yb = y_dev
            opt.zero_grad(set_to_none=True)
            pred = probe(xb)
            # Sum across the 3 independent targets (mean over batch and 2 coords) so each gets full gradient scale.
            loss = ((pred - yb) ** 2).mean(dim=(0, 2)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
    probe.eval()
    return probe
