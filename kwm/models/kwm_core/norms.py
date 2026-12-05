"""Idempotent per-token normalizations for the knowledge state K (see docs/method_overview.md).

Every update to K — by the prediction model P and by the correction model C —
ends with one of these normalizations so open-loop rollouts stay on a fixed
scale and distances between predicted and corrected states are always measured
in the same geometry.

Why idempotent norms only:
    Both P and C start with zero-initialized residual projections, so at step 0
    their update is ``norm(K + 0)``. With an idempotent norm (no learned affine
    scale or shift), normalizing an already-normalized K is a no-op, so
    "nothing changes" truly holds as the starting behavior.

Scale note across the three options:
    - ``"layernorm"``: zero mean and unit variance per token (||k||_2 = sqrt(d_K)).
    - ``"rmsnorm"``: unit RMS per token (||k||_2 = sqrt(d_K)). Without an affine
      gain, RMSNorm is already a sphere projection onto radius sqrt(d_K), which
      matches LayerNorm's O(1) per-dimension scale.
    - ``"sphericalnorm"``: L2 unit-sphere projection (||k||_2 = 1). Same sphere
      geometry as RMSNorm, but scaled down by ``1 / sqrt(d_K)`` per coordinate
      and ``1 / d_K`` in squared token distance. ``K_coord_scale``,
      ``K_noise_sigma``, ``K_var_gamma`` and ``K_dist_tau`` convert
      dimensionless settings (normalized to unit per-coordinate RMS) into the
      active norm's coordinate scale automatically.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

K_NORMS = ("layernorm" , "rmsnorm" , "sphericalnorm")  # allowed names for make_K_norm


class SphericalNorm(nn.Module):
    """Parameter-free L2 normalization onto the unit sphere along the last axis.

    Args:
        eps: small floor on the denominator norm so zero vectors stay finite.

    Shapes:
        (..., d) -> (..., d), each vector of L2 norm 1 (or 0 if all zeros).
    """

    def __init__(self , eps: float = 1e-12):
        """Store the numerical floor ``eps`` (see the class docstring)."""
        super().__init__()
        self.eps = eps                                              # guards against division by zero on zero tokens

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., d): divide each token by max(||x||_2, eps)."""
        return F.normalize(x , p=2 , dim=-1 , eps=self.eps)         # unit sphere along the feature axis


def make_K_norm(name: str , d_K: int) -> nn.Module:
    """Build an idempotent, parameter-free normalization layer for tokens of width ``d_K``.

    Args:
        name: one of ``K_NORMS`` (``"layernorm" | "rmsnorm" | "sphericalnorm"``).
        d_K: knowledge token width, passed to ``LayerNorm`` and ``RMSNorm``.

    Returns:
        An ``nn.Module`` mapping ``(..., d_K) -> (..., d_K)``.
    """
    match name:
        case "layernorm":
            return nn.LayerNorm(d_K , elementwise_affine=False)           # zero mean, unit variance per token
        case "rmsnorm":
            # Explicit eps avoids PyTorch's dtype-dependent default (~7.8e-3 in bf16 vs ~1.2e-7 in fp32).
            return nn.RMSNorm(d_K , eps=1e-6 , elementwise_affine=False)  # radius sqrt(d_K) sphere, O(1) per dim
        case "sphericalnorm":
            return SphericalNorm()                                        # unit sphere (radius 1); see module docstring on scale
        case _:                                                           # fail loudly on unknown norm names
            raise ValueError(f"norm must be one of {K_NORMS}; got {name!r}")


def K_coord_scale(name: str , d_K: int) -> float:
    """Per-coordinate RMS scale of tokens normalized by ``name`` at width ``d_K``.

    - ``"layernorm"`` / ``"rmsnorm"``: tokens have L2 radius ``sqrt(d_K)`` ->
      per-coordinate RMS ``1.0``.
    - ``"sphericalnorm"``: tokens have L2 radius ``1`` -> per-coordinate RMS
      ``1 / sqrt(d_K)``.
    """
    if d_K < 1:                                                           # width must be positive before taking sqrt
        raise ValueError(f"d_K must be >= 1; got {d_K}")
    match name:
        case "layernorm" | "rmsnorm":
            return 1.0                                                    # per-coordinate RMS is 1
        case "sphericalnorm":
            return 1.0 / math.sqrt(d_K)                                   # per-coordinate RMS is 1 / sqrt(d_K)
        case _:                                                           # fail loudly on unknown norm names
            raise ValueError(f"norm must be one of {K_NORMS}; got {name!r}")


def K_noise_sigma(noise_scale: float , name: str , d_K: int) -> float:
    """Convert a norm-invariant ``noise_scale`` into per-coordinate Gaussian std ``sigma``.

    ``noise_scale`` is the noise-to-signal ratio ``||sigma * eps||_2 / ||k||_2``
    before projecting back onto ``K_norm``'s manifold, so one setting produces
    the same angular perturbation regardless of which norm or width is chosen.

    Args:
        noise_scale: dimensionless noise-to-signal ratio (>= 0; 0 disables noise).
        name: one of ``K_NORMS`` (``"layernorm" | "rmsnorm" | "sphericalnorm"``).
        d_K: knowledge token width (>= 1).

    Returns:
        Per-coordinate Gaussian standard deviation ``sigma``.
    """
    if noise_scale < 0:                                                   # standard deviation is non-negative
        raise ValueError(f"noise_scale must be >= 0; got {noise_scale}")
    return float(noise_scale) * K_coord_scale(name , d_K)                 # linear in per-coordinate RMS


def K_var_gamma(gamma_var: float , name: str , d_K: int) -> float:
    """Convert a norm-invariant ``gamma_var`` std floor into the active ``K_norm``'s coordinate scale.

    Per-coordinate standard deviation scales linearly with ``K_coord_scale``
    (``1`` under ``rmsnorm`` / ``layernorm``, ``1 / sqrt(d_K)`` under
    ``sphericalnorm``), so one ``loss.gamma_var`` asks for the same relative
    spread across norms.
    """
    if gamma_var < 0:                                                     # standard deviation target is non-negative
        raise ValueError(f"gamma_var must be >= 0; got {gamma_var}")
    return float(gamma_var) * K_coord_scale(name , d_K)                   # linear in per-coordinate RMS


def K_dist_tau(tau: float , name: str , d_K: int) -> float:
    """Convert a norm-invariant squared-distance floor ``tau`` into the active ``K_norm``'s scale.

    ``KWMBase.token_dist`` averages squared coordinate differences, which scale
    with ``K_coord_scale ** 2`` (``1`` under ``rmsnorm`` / ``layernorm``,
    ``1 / d_K`` under ``sphericalnorm``), so one ``loss.tau`` sets the same
    angular free-distance floor across norms.
    """
    if tau < 0:                                                           # squared distance floor is non-negative
        raise ValueError(f"tau must be >= 0; got {tau}")
    scale = K_coord_scale(name , d_K)
    return float(tau) * (scale * scale)                                   # quadratic in per-coordinate RMS
