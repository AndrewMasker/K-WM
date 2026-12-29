"""RDMReg (Rectified Distribution-Matching Regularizer) and RepReLU for K-WM-Lp (see docs/subsystems/lp_grounding.md).

Matches per-timestep batch distributions of stateless visual observation
embeddings ``e = E(O_vis)`` to a fixed target prior (default: Rectified
Laplace, p = 1) using two complementary exact 1D 2-Wasserstein terms:

1. **Random Cramér-Wold slices** (``L_rdmreg_slice``): projects ``e`` and fresh
   i.i.d. target samples ``y`` onto random unit directions on ``S^{d - 1}``,
   enforcing joint independence / decorrelation across coordinates.
2. **Axis-aligned exact quantiles** (``L_rdmreg_axis``, weighted by
   ``axis_weight``): matches each coordinate's sorted batch values directly
   against the deterministic midpoint quantiles ``q_k = F^{-1}((k + 0.5) / B)``
   of the resolved prior, preventing bimodal per-coordinate variance/sparsity
   collapse that high-dimensional random projections average over.

Unit post-rectification variance scaling
----------------------------------------
When ``scale`` is ``None``, ``resolve_rdmreg_params`` scales the underlying
pre-rectification distribution so that the post-rectification marginal variance
is strictly ``1.0`` across every ``(prior, rectify, mu)`` choice:

- ``laplace,  rectify=True,  mu=0`` -> ``scale = sqrt(4 / 3)`` (~1.1547)
- ``gaussian, rectify=True,  mu=0`` -> ``scale = 1 / sqrt(0.5 - 1 / (2 * pi))`` (~1.713)
- ``laplace,  rectify=False``       -> ``scale = 1 / sqrt(2)`` (~0.7071)
- ``gaussian, rectify=False``       -> ``scale = 1.0``

Because ``ReLU(c * X) = c * ReLU(X)`` for ``c > 0``, scaling ``(mu, base_scale)``
by ``1 / std_Y`` preserves the exact sparsity fraction ``P(X <= 0)`` while
keeping ``L_obs``, ``L_roll_obs``, and ``L_rdmreg`` on the exact same ``Var = 1``
scale as ``kwm_patch``'s LayerNorm'd ``L_pred_viz``, so loss weights do not need
retuning across ``laplace``/``gaussian``, ``rectify``, or ``mu`` ablations.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import RDMREG_PRIORS, REP_RELU_SURROGATES

_SQRT_2 = math.sqrt(2.0)                            # Gaussian inverse-CDF scale sqrt(2) * erfinv(2p - 1)
_INV_SQRT_2 = 1.0 / _SQRT_2                         # unit-variance Laplace scale (Var = 2 * b^2 = 1)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)      # standard normal PDF peak phi(0)


def rep_relu(x: torch.Tensor, surrogate: str = "softplus") -> torch.Tensor:
    """Exact ReLU forward pass (true zeros) with a smooth surrogate backward pass.

    Args:
        x: arbitrary tensor of pre-activations.
        surrogate: ``"softplus"`` (strictly positive sigmoid derivative everywhere,
            default) or ``"gelu"`` (LpWM paper surrogate).
    """
    if surrogate == "softplus":
        smooth = F.softplus(x)                                       # derivative is sigmoid(x) in (0, 1): never flips sign
    elif surrogate == "gelu":
        smooth = F.gelu(x)                                           # LpWM paper surrogate
    else:                                                            # fail loudly on unknown surrogate names
        raise ValueError(f"surrogate must be one of {REP_RELU_SURROGATES}; got {surrogate!r}")
    return x.relu().detach() + (smooth - smooth.detach())            # exact ReLU(x) forward (0.0 added), d(smooth)/dx backward


def rectified_moments(prior: str, rectify: bool, mu: float, scale: float) -> tuple[float, float]:
    """Exact closed-form ``(mean, variance)`` of ``Y = ReLU(X)`` (or ``X``) for ``X ~ Prior(mu, scale)``."""
    if prior not in RDMREG_PRIORS:                                   # fail loudly on unknown prior names
        raise ValueError(f"prior must be one of {RDMREG_PRIORS}; got {prior!r}")
    if scale <= 0.0:                                                 # distribution scale must be strictly positive
        raise ValueError(f"scale must be > 0; got {scale}")

    if not rectify:                                                  # dense unrectified prior: standard moments
        if prior == "laplace":
            return float(mu), 2.0 * scale * scale
        return float(mu), scale * scale

    if prior == "laplace":
        b = float(scale)
        if mu <= 0.0:
            # For X > 0 with mu <= 0, the right tail is an exponential scaled by p = P(X > 0) = 0.5 * exp(mu / b).
            p = 0.5 * math.exp(mu / b)
            mean = p * b
            var = p * (2.0 - p) * b * b
            return mean, var
        # For mu > 0, integrate X >= 0 across [0, mu] and [mu, inf).
        q = math.exp(-mu / b)
        mean = mu + 0.5 * b * q
        ex2 = mu * mu + 2.0 * b * b - b * b * q
        return mean, max(ex2 - mean * mean, 0.0)

    # Rectified Gaussian: closed-form moments in terms of standard normal CDF Phi and PDF phi at z = mu / sigma.
    z = mu / scale
    phi = math.exp(-0.5 * z * z) * _INV_SQRT_2PI
    cdf = 0.5 * (1.0 + math.erf(z * _INV_SQRT_2))
    mean = scale * (z * cdf + phi)
    ex2 = (scale * scale) * ((z * z + 1.0) * cdf + z * phi)
    return mean, max(ex2 - mean * mean, 0.0)


def resolve_rdmreg_params(prior: str, rectify: bool, mu: float, scale: float | None) -> tuple[float, float]:
    """Resolve ``(eff_mu, eff_scale)`` for sampling or evaluating the pre-rectification prior.

    When ``scale`` is given explicitly, returns ``(mu, scale)`` unchanged.
    When ``scale`` is ``None``, interprets ``mu`` in unit pre-rectification std
    units and rescales ``(mu, base_scale)`` by ``1 / std_Y`` so the resulting
    target distribution has exact marginal variance ``1.0`` without changing
    its sparsity fraction ``P(X <= 0)``.
    """
    if prior not in RDMREG_PRIORS:                                   # fail loudly on unknown prior names
        raise ValueError(f"prior must be one of {RDMREG_PRIORS}; got {prior!r}")
    if scale is not None:                                            # explicit caller scale: use verbatim
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0 or None; got {scale}")
        return float(mu), float(scale)

    base_scale = _INV_SQRT_2 if prior == "laplace" else 1.0          # unit pre-rectification variance
    _, var = rectified_moments(prior, rectify, mu, base_scale)
    if var <= 1e-12:                                                 # extreme negative mu collapses all mass to 0
        raise ValueError(f"mu={mu} underflows post-rectification variance ({var:.3e}); choose a larger mu or explicit scale")
    inv_std = 1.0 / math.sqrt(var)                                   # positive scalar preserves sparsity P(X <= 0)
    return float(mu) * inv_std, base_scale * inv_std


def sample_rdmreg_target(
    shape: tuple[int, ...],
    *,
    prior: str = "laplace",
    rectify: bool = True,
    mu: float = 0.0,
    scale: float | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample i.i.d. detached target draws of ``shape`` directly on ``device`` (no CPU-GPU sync)."""
    eff_mu, eff_scale = resolve_rdmreg_params(prior, rectify, mu, scale)
    if prior == "gaussian":
        x = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        y = eff_mu + eff_scale * x
    else:
        # Exact inverse CDF for Laplace(eff_mu, eff_scale) on-device: for U ~ Unif(-1, 1),
        # -sign(U) * log(1 - |U|) ~ Laplace(0, 1). Clamping |U| keeps log1p finite.
        u = torch.rand(shape, device=device, dtype=dtype, generator=generator) * 2.0 - 1.0
        eps = torch.finfo(dtype).eps
        y = eff_mu - eff_scale * u.sign() * torch.log1p(-u.abs().clamp(max=1.0 - eps))
    return y.relu() if rectify else y


def rdmreg_quantiles(
    n: int,
    *,
    prior: str = "laplace",
    rectify: bool = True,
    mu: float = 0.0,
    scale: float | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic midpoint quantiles ``q_k = F^{-1}((k + 0.5) / n)`` (sorted ascending, shape ``(n,)``).

    Computed directly on ``device`` in closed form with zero SciPy dependency
    and zero Monte Carlo variance. For ``rectify=True``, applies ``ReLU`` to
    the pre-rectification quantiles, placing exact zeros on the left-tail mass
    ``P(X <= 0)`` and smooth exponential/Gaussian quantiles on the active tail.
    """
    if n < 1:                                                        # quantile grid needs at least one point
        raise ValueError(f"n must be >= 1; got {n}")
    eff_mu, eff_scale = resolve_rdmreg_params(prior, rectify, mu, scale)
    p = (torch.arange(n, device=device, dtype=dtype) + 0.5) / n      # (n,) strictly in (0, 1)
    u = 2.0 * p - 1.0                                                # (n,) strictly in (-1, 1)
    if prior == "laplace":
        q = eff_mu - eff_scale * u.sign() * torch.log1p(-u.abs())
    else:
        q = eff_mu + eff_scale * _SQRT_2 * torch.erfinv(u)
    return q.relu() if rectify else q


def rdmreg_loss_parts(
    e: torch.Tensor,
    *,
    prior: str = "laplace",
    rectify: bool = True,
    mu: float = 0.0,
    scale: float | None = None,
    n_slices: int = 256,
    axis_weight: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-timestep RDMReg loss and its two parts: ``(total, slice_loss, axis_loss)``.

    Args:
        e: target embeddings of shape ``(B, d)`` or ``(B, T, d)``. For 3D inputs,
            each timestep ``t`` is matched independently across the batch axis ``B``
            and averaged over ``T``.
        prior: ``"laplace"`` or ``"gaussian"``.
        rectify: if True, apply ReLU to the target distribution.
        mu: pre-rectification location (in unit pre-rectification std units when
            ``scale is None``).
        scale: explicit pre-rectification scale, or ``None`` for unit
            post-rectification variance.
        n_slices: number of Cramér-Wold random unit directions per timestep.
        axis_weight: weight on the coordinate-wise exact-quantile 1D ``W_2^2``
            term (``0.0`` recovers pure random-slice RDMReg with no gradient
            from ``axis_loss``).
        generator: optional ``torch.Generator`` on ``e.device`` for deterministic
            tests.

    Returns:
        ``(total, slice_loss, axis_loss)`` as scalar float32 tensors, where
        ``total = slice_loss + axis_weight * axis_loss`` (or ``slice_loss``
        alone when ``axis_weight == 0.0``). All three return ``0.0`` when
        ``B < 2`` (e.g. a trailing size-1 validation batch), matching
        ``KWMBase.var_floor``.
    """
    if e.ndim == 2:                                                  # (B, d) -> (1, B, d)
        e_t = e.float().unsqueeze(0)
    elif e.ndim == 3:                                                # (B, T, d) -> (T, B, d): sort per timestep over B
        e_t = e.float().transpose(0, 1)
    else:                                                            # fail loudly on unexpected tensor rank
        raise ValueError(f"expected 2D (B, d) or 3D (B, T, d) embeddings, got shape {tuple(e.shape)}")

    if n_slices < 1:                                                 # sliced Wasserstein needs at least one projection
        raise ValueError(f"n_slices must be >= 1; got {n_slices}")
    if axis_weight < 0.0:                                            # axis-aligned weight is non-negative
        raise ValueError(f"axis_weight must be >= 0; got {axis_weight}")

    T, B, d = e_t.shape
    if B < 2:                                                        # batch distribution matching is degenerate for B < 2
        zero = e_t.new_zeros(())
        return zero, zero, zero

    # Sample fresh detached targets of shape (T, B, d) in float32 directly on e's device.
    y = sample_rdmreg_target(
        (T, B, d), prior=prior, rectify=rectify, mu=mu, scale=scale,
        device=e_t.device, dtype=torch.float32, generator=generator,
    )

    # Fresh Cramér-Wold unit projection directions per timestep: (T, d, n_slices) on S^{d - 1}.
    c = torch.randn(T, d, n_slices, device=e_t.device, dtype=torch.float32, generator=generator)
    c = c / c.norm(dim=1, keepdim=True).clamp_min(1e-8)

    # Exact 1D W_2^2 on each random slice + each coordinate axis against deterministic quantiles.
    # Autocast is switched off here because it runs bmm in bf16 even on float32
    # inputs, which would round the projections before they are sorted.
    with torch.autocast(device_type=e_t.device.type, enabled=False):
        u_sorted = torch.bmm(e_t, c).sort(dim=1).values              # (T, B, n_slices)
        v_sorted = torch.bmm(y, c).sort(dim=1).values                # (T, B, n_slices)
        slice_loss = (u_sorted - v_sorted).pow(2).mean()

        q = rdmreg_quantiles(
            B, prior=prior, rectify=rectify, mu=mu, scale=scale,
            device=e_t.device, dtype=torch.float32,
        )                                                            # (B,) exact sorted prior quantiles
        if axis_weight > 0.0:                                        # live axis-aligned term: prevents bimodal std/sparsity collapse
            e_sorted = e_t.sort(dim=1).values                        # (T, B, d)
            axis_loss = (e_sorted - q[None, :, None]).pow(2).mean()
            total = slice_loss + axis_weight * axis_loss
        else:                                                        # axis_weight == 0: pure random-slice RDMReg (detached diagnostic)
            e_sorted = e_t.detach().sort(dim=1).values               # (T, B, d)
            axis_loss = (e_sorted - q[None, :, None]).pow(2).mean()
            total = slice_loss
        return total, slice_loss, axis_loss


def rdmreg_loss(
    e: torch.Tensor,
    *,
    prior: str = "laplace",
    rectify: bool = True,
    mu: float = 0.0,
    scale: float | None = None,
    n_slices: int = 256,
    axis_weight: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Per-timestep sliced + axis-aligned 1D 2-Wasserstein loss (see ``rdmreg_loss_parts``)."""
    total, _, _ = rdmreg_loss_parts(
        e, prior=prior, rectify=rectify, mu=mu, scale=scale,
        n_slices=n_slices, axis_weight=axis_weight, generator=generator,
    )
    return total
