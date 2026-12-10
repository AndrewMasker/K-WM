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
4. **Shared visual-patch pose probe:** ``SpatialPatchPoseProbe`` and
   ``fit_spatial_patch_pose_probe``. A translation-equivariant, 1-layer
   multi-head cross-attention probe trained solely on *real* DINOv2 visual
   patch grids ``(N, P, D_v)`` so multiple world models can be scored for
   pusher position (px), T-block position (px), and T-block orientation (deg)
   with the exact same frozen estimator.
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


# --------------------------------------- spatial visual-patch pose probe


def _patch_grid_uv(n_patches: int) -> torch.Tensor:
    """Normalized 2D patch-center coordinates ``(P, 2)`` in ``[-1, 1]^2`` for a square ``G x G`` grid.

    Patches are ordered row-major (top-to-bottom ``v``, left-to-right ``u``),
    matching DINOv2's patchify order. Raises ``ValueError`` if ``n_patches`` is
    not a positive perfect square.
    """
    side = math.isqrt(n_patches)
    if n_patches < 1 or side * side != n_patches:
        raise ValueError(f"visual patch count must be a positive square grid (G * G); got {n_patches}")
    centers = ((torch.arange(side, dtype=torch.float32) + 0.5) / side) * 2.0 - 1.0  # [-1, 1] patch centers
    # meshgrid(indexing="ij"): row index -> v (y), col index -> u (x).
    gv, gu = torch.meshgrid(centers, centers, indexing="ij")
    return torch.stack([gu.reshape(-1), gv.reshape(-1)], dim=-1)  # (P, 2): [u, v] per patch


class SpatialPatchPoseProbe(nn.Module):
    """Translation-equivariant 1-layer multi-head spatial-softmax probe over visual patch grids.

    Predicts three independent 2D targets from a frozen DINOv2 patch grid
    ``(B, P, D_v)`` in one vectorized pass: ``0 = pusher (x, y)``,
    ``1 = T-block (x, y)``, and ``2 = T-block (cos, sin)``.

    Attention keys use visual features only (strictly translation-equivariant:
    a query trained to find the blue pusher or a part of the T-block works at
    any board location). Each head computes the spatial center of mass
    ``(u_bar, v_bar)`` of its attention map over the 2D patch grid (spatial
    softmax), and a tiny linear readout ``W_coord`` maps the ``H`` heads'
    2D coordinates to each target (capturing object centroids directly and
    T-block orientation from relative part coordinates without overfitting
    high-dimensional visual features).
    """

    def __init__(
        self, n_patches: int, visual_dim: int, n_heads: int, x_scale: float,
        y_mu: np.ndarray, y_std: np.ndarray, generator: torch.Generator,
    ) -> None:
        """Build the spatial grid coordinates, content queries, and coordinate readout."""
        super().__init__()
        self.n_patches = n_patches
        self.visual_dim = visual_dim
        self.n_heads = n_heads
        self.inv_sqrt_d = 1.0 / math.sqrt(visual_dim)
        self.register_buffer("grid_uv", _patch_grid_uv(n_patches))                  # (P, 2) in [-1, 1]^2
        self.register_buffer("x_scale", torch.tensor(float(x_scale), dtype=torch.float32))
        self.register_buffer("y_mu", torch.as_tensor(y_mu, dtype=torch.float32))    # (3, 2)
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))  # (3, 2)
        # Small random queries break head symmetry; alternating +/- I/H coordinate init aligns heads with (u, v) axes
        # from step 0 so both object centroids and relative part vectors (for orientation) converge reliably across seeds.
        self.queries = nn.Parameter(torch.randn(3, n_heads, visual_dim, generator=generator) * 0.02)
        w_init = torch.zeros(3, n_heads, 2, 2)
        for h in range(n_heads):
            sign = 1.0 if h % 2 == 0 else -1.0
            w_init[:, h, 0, 0] = sign / n_heads
            w_init[:, h, 1, 1] = sign / n_heads
        self.W_coord = nn.Parameter(
            w_init.reshape(3, n_heads * 2, 2) + torch.randn(3, n_heads * 2, 2, generator=generator) * 0.02
        )
        self.b_out = nn.Parameter(torch.zeros(3, 2))

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``patches (B, P, D_v)`` -> ``(standardized_pred (B, 3, 2), attn (B, 3, H, P))``."""
        x_norm = patches / self.x_scale                                            # fixed global training RMS scale
        raw_logits = torch.einsum("bpd,thd->bthp", x_norm, self.queries) * self.inv_sqrt_d
        # Soft-cap logits to +/- 15 so softmax stays sharp (e^15 focus) without saturating into dead gradients.
        logits = 15.0 * torch.tanh(raw_logits / 15.0)
        attn = torch.softmax(logits, dim=-1)                                       # (B, 3, H, P)
        coords = torch.einsum("bthp,pc->bthc", attn, self.grid_uv)                 # (B, 3, H, 2): spatial softmax
        b = patches.shape[0]
        pred = torch.einsum("btk,tko->bto", coords.reshape(b, 3, -1), self.W_coord) + self.b_out
        return pred, attn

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
                pb, _ = self.forward(xb)
                pb = pb * self.y_std + self.y_mu                                   # invert target standardization
                preds.append(pb.float().cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float64)


def fit_spatial_patch_pose_probe(
    patches_train: torch.Tensor | np.ndarray,
    states_train: np.ndarray,
    n_heads: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> SpatialPatchPoseProbe:
    """Fit the shared frozen ``SpatialPatchPoseProbe`` in fp32 on real training-split DINOv2 patch tokens."""
    if isinstance(patches_train, np.ndarray):
        x_tr = torch.from_numpy(np.ascontiguousarray(patches_train, dtype=np.float32))
    else:
        x_tr = patches_train.detach().float().contiguous().cpu()
    if x_tr.ndim != 3:
        raise ValueError(f"expected 3D patches_train (N, P, D_v), got shape {tuple(x_tr.shape)}")
    n, n_patches, visual_dim = x_tr.shape
    if n < 1:
        raise ValueError("patches_train must contain at least 1 frame")

    y_tr = pack_pose_targets(states_train)                                         # (N, 3, 2)
    x_scale = max(float(torch.sqrt((x_tr.double() ** 2).mean()).item()), 1e-6)     # single global RMS scale
    y_mu = y_tr.mean(axis=0)                                                       # (3, 2)
    y_std = np.maximum(y_tr.std(axis=0), 1e-6)                                     # (3, 2): never divide by zero
    y_norm = (y_tr - y_mu) / y_std                                                 # standardized targets (N, 3, 2)

    # Exit inference_mode and disable any outer bf16 autocast (kwm/eval.py) before creating parameters or running
    # backward(): running probe autograd and AdamW inside CUDA bf16 autocast can destabilize the linear readout.
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        gen = torch.Generator().manual_seed(derive_seed(seed, "spatial_patch_pose_probe"))
        probe = SpatialPatchPoseProbe(n_patches, visual_dim, n_heads, x_scale, y_mu, y_std, gen).to(device)
        y_dev = torch.from_numpy(y_norm).to(device)
        batch_size = min(256, n)
        # Keep training patches on device when reasonable (typical ~1500 frames x 196 x 384 fp32 is ~450 MB);
        # otherwise index minibatches from CPU so large probe_episodes stay bounded in VRAM.
        keep_on_device = (x_tr.numel() * 4) <= 1_000_000_000
        x_src = x_tr.to(device) if keep_on_device else x_tr

        base_lr = 2e-2
        opt = torch.optim.AdamW(
            [
                {"params": [probe.queries], "weight_decay": 1e-2},
                {"params": [probe.W_coord, probe.b_out], "weight_decay": 0.0},
            ],
            lr=base_lr,
        )
        for step in range(steps):
            frac = step / max(steps - 1, 1)
            lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))  # cosine decay down to 5%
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
            pred, _ = probe(xb)
            # Sum across the 3 independent targets (mean over batch and 2 coords) so each gets full gradient scale.
            loss = ((pred - yb) ** 2).mean(dim=(0, 2)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
    probe.eval()
    return probe
