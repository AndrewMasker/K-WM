"""Learned-target Lp K-WM settings (``kwm_lp``): the one place each setting and default is written.

Inherits the shared filter and proprioception-readout settings from
``KWMCoreConfig`` and ``CoreLossConfig`` (``kwm/models/kwm_core/config.py``)
and adds the stateless visual target encoder E (``TargetEncoderConfig``),
content-query prediction head H (``ObsHeadConfig``), RDMReg target-distribution
settings (``RDMRegConfig``), and Lp visual grounding loss weights
(``LpLossConfig``):

- ``TargetEncoderConfig``: ``cfg.target_encoder`` (target_encoder.py, visual-only E)
- ``ObsHeadConfig``:       ``cfg.obs_head``       (obs_head.py, H)
- ``RDMRegConfig``:        ``cfg.rdmreg``         (rdmreg.py, prior, slicing & axis matching)
- ``LpLossConfig``:        ``cfg.loss``           (extends ``CoreLossConfig`` with L_obs, L_roll_obs, L_rdmreg)
- ``KWMLpConfig``:         top-level ``model=kwm_lp`` schema (``kwm_lp_schema``)

Hydra and ``KWMLp.from_config(...)`` merge nested dicts and dotted overrides
(e.g. ``model.d_target=128``, ``model.rdmreg.axis_weight=0.0``,
``model.rdmreg.prior=gaussian``, ``model.rdmreg.rectify=false``) onto
``KWMLpConfig``, so unknown keys or wrong types inside any sub-config fail at
startup.

Kept free of torch so Hydra schemas load without importing PyTorch or model code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from kwm.models.kwm_core.config import CoreLossConfig, KWMCoreConfig, ProprioReadoutConfig  # noqa: F401

RDMREG_PRIORS = ("laplace", "gaussian")             # allowed prior families for RDMReg (p = 1 vs. p = 2)
REP_RELU_SURROGATES = ("softplus", "gelu")          # allowed smooth backward surrogates for RepReLU


@dataclass
class TargetEncoderConfig:
    """Stateless visual-only target encoder E on O_{t+1}^{vis} (target_encoder.py)."""

    d_obs: int = 384                    # width of E's own embedded visual patch tokens (separate from R)
    d_pos: int = 64                     # width of E's 2D sin-cos position code; must be divisible by 4
    n_queries: int = 4                  # learned pooling queries attending over visual patch tokens
    d_enc: int = 256                    # query token width inside E's cross-attention stack; divisible by n_heads
    depth: int = 2                      # depth of E's cross-attention transformer
    n_heads: int = 8                    # attention heads in E's transformer; must divide d_enc
    hidden_ratio: float = 4.0           # MLP expansion factor inside E's transformer
    d_proj: int = 512                   # hidden width of E's 2-layer projector MLP after flattening queries
    dropout: float = 0.0                # dropout inside E's transformer only (0.0 avoids train/eval target shift)

    def __post_init__(self) -> None:
        """Reject invalid dimensions, head counts, and dropout rates at startup."""
        if self.d_obs < 1:                                           # observation width must be positive
            raise ValueError(f"target_encoder.d_obs must be >= 1; got {self.d_obs}")
        if self.d_pos < 4 or self.d_pos % 4 != 0:                    # 2D sin-cos uses 4 channels per frequency band
            raise ValueError(f"target_encoder.d_pos must be positive and divisible by 4; got {self.d_pos}")
        if self.n_queries < 1:                                       # pooling needs at least one query
            raise ValueError(f"target_encoder.n_queries must be >= 1; got {self.n_queries}")
        if self.d_enc < 1:                                           # query token width must be positive
            raise ValueError(f"target_encoder.d_enc must be >= 1; got {self.d_enc}")
        if self.depth < 1:                                           # transformer stack needs at least one block
            raise ValueError(f"target_encoder.depth must be >= 1; got {self.depth}")
        if self.n_heads < 1 or self.d_enc % self.n_heads != 0:       # heads must evenly split d_enc
            raise ValueError(f"target_encoder.d_enc ({self.d_enc}) must be divisible by n_heads ({self.n_heads})")
        if self.hidden_ratio <= 0:                                   # MLP hidden width must be positive
            raise ValueError(f"target_encoder.hidden_ratio must be > 0; got {self.hidden_ratio}")
        if self.d_proj < 1:                                          # projector hidden width must be positive
            raise ValueError(f"target_encoder.d_proj must be >= 1; got {self.d_proj}")
        if not 0.0 <= self.dropout < 1.0:                            # PyTorch Dropout requires [0, 1)
            raise ValueError(f"target_encoder.dropout must be in [0, 1); got {self.dropout}")


@dataclass
class ObsHeadConfig:
    """Content-query observation-embedding prediction head H on K (obs_head.py)."""

    n_queries: int = 4                  # learned content queries cross-attending into K (mirrors E's pooling queries)
    d_head: int = 256                   # query token width inside H's cross-attention stack; divisible by n_heads
    depth: int = 1                      # thin cross-attention stack (keeps dynamics in P and K)
    n_heads: int = 8                    # attention heads in H's transformer; must divide d_head
    hidden_ratio: float = 4.0           # MLP expansion factor inside H's transformer
    dropout: float = 0.1                # dropout inside H's transformer only (no dropout on output linear head)

    def __post_init__(self) -> None:
        """Reject invalid dimensions, head counts, and dropout rates at startup."""
        if self.n_queries < 1:                                       # readout needs at least one query
            raise ValueError(f"obs_head.n_queries must be >= 1; got {self.n_queries}")
        if self.d_head < 1:                                          # query token width must be positive
            raise ValueError(f"obs_head.d_head must be >= 1; got {self.d_head}")
        if self.depth < 1:                                           # transformer stack needs at least one block
            raise ValueError(f"obs_head.depth must be >= 1; got {self.depth}")
        if self.n_heads < 1 or self.d_head % self.n_heads != 0:      # heads must evenly split d_head
            raise ValueError(f"obs_head.d_head ({self.d_head}) must be divisible by n_heads ({self.n_heads})")
        if self.hidden_ratio <= 0:                                   # MLP hidden width must be positive
            raise ValueError(f"obs_head.hidden_ratio must be > 0; got {self.hidden_ratio}")
        if not 0.0 <= self.dropout < 1.0:                            # PyTorch Dropout requires [0, 1)
            raise ValueError(f"obs_head.dropout must be in [0, 1); got {self.dropout}")


@dataclass
class RDMRegConfig:
    """RDMReg target distribution, Cramér-Wold slicing, axis-aligned matching, and RepReLU settings (rdmreg.py)."""

    prior: str = "laplace"              # laplace (p = 1, heavy positive tail) | gaussian (p = 2, LeWM-style when rectify=False)
    rectify: bool = True                # True: ReLU target + RepReLU on E & H; False: dense prior + identity link
    mu: float = 0.0                     # pre-rectification location in unit pre-rectification std units (0 -> 50% zeros, < 0 -> sparser)
    scale: Optional[float] = None       # explicit pre-rectification scale; None auto-scales to exact unit post-rectification variance
    n_slices: int = 256                 # random unit projection directions per timestep on S^{d_target - 1}
    axis_weight: float = 1.0            # weight on coordinate-wise exact-quantile 1D W_2^2 (0.0 = pure random-slice RDMReg)
    rep_relu_surrogate: str = "softplus"  # softplus (strictly positive derivative) | gelu (LpWM paper)

    def __post_init__(self) -> None:
        """Reject unknown priors, non-positive scales/slice counts, negative weights, and unknown surrogates at startup."""
        if self.prior not in RDMREG_PRIORS:                          # fail loudly on unknown prior names
            raise ValueError(f"rdmreg.prior must be one of {RDMREG_PRIORS}; got {self.prior!r}")
        if self.scale is not None and self.scale <= 0:               # distribution scale must be strictly positive
            raise ValueError(f"rdmreg.scale must be > 0 or None; got {self.scale}")
        if self.n_slices < 1:                                        # sliced Wasserstein needs at least one projection
            raise ValueError(f"rdmreg.n_slices must be >= 1; got {self.n_slices}")
        if self.axis_weight < 0.0:                                   # axis-aligned marginal weight is non-negative
            raise ValueError(f"rdmreg.axis_weight must be >= 0; got {self.axis_weight}")
        if self.rep_relu_surrogate not in REP_RELU_SURROGATES:       # fail loudly on unknown RepReLU surrogates
            raise ValueError(
                f"rdmreg.rep_relu_surrogate must be one of {REP_RELU_SURROGATES}; got {self.rep_relu_surrogate!r}"
            )


@dataclass
class LpLossConfig(CoreLossConfig):
    """Training-loss settings for ``KWMLp.loss`` (extends ``CoreLossConfig`` with visual Lp grounding terms)."""

    # Visual Lp grounding weights (each term is multiplied by its l_<term>)
    l_obs: float = 1.0                  # L_obs: H(K_hat_closed) vs. stateless visual E(O_vis[1:T]) (matches kwm_patch's l_pred_viz)
    l_roll_obs: float = 0.5             # L_roll_obs: H(K_open) vs. live E(O_vis_open) (matches l_roll_match / l_roll_rec_viz)
    l_rdmreg: float = 1.0               # L_rdmreg: per-timestep sliced + axis-aligned 1D 2-Wasserstein regularizer on E(O_vis[1:T])

    def __post_init__(self) -> None:
        """Validate inherited core loss settings plus Lp grounding weights."""
        super().__post_init__()
        if self.l_obs < 0:                                           # loss weights are non-negative
            raise ValueError(f"loss.l_obs must be >= 0; got {self.l_obs}")
        if self.l_roll_obs < 0:                                      # loss weights are non-negative
            raise ValueError(f"loss.l_roll_obs must be >= 0; got {self.l_roll_obs}")
        if self.l_rdmreg < 0:                                        # loss weights are non-negative
            raise ValueError(f"loss.l_rdmreg must be >= 0; got {self.l_rdmreg}")


@dataclass
class KWMLpConfig(KWMCoreConfig):
    """Every learned-target Lp K-WM setting, with Push-T defaults."""

    # How to build it (read by the registry and KWMLp.from_config, not by the network)
    name: str = "kwm_lp"                # the package kwm/registry.py imports (kwm/models/kwm_lp/)

    # Target embedding width shared by E, H, and RDMReg
    d_target: int = 64                  # ~32 active dims at 50% sparsity; compact visual code for Push-T and smooth CEM basin

    # Learned-target visual grounding submodules and full training-loss config
    target_encoder: TargetEncoderConfig = field(default_factory=TargetEncoderConfig)
    obs_head: ObsHeadConfig = field(default_factory=ObsHeadConfig)
    rdmreg: RDMRegConfig = field(default_factory=RDMRegConfig)
    loss: LpLossConfig = field(default_factory=LpLossConfig)

    def __post_init__(self) -> None:
        """Validate inherited core counts plus ``d_target``."""
        super().__post_init__()
        if self.d_target < 1:                                        # target embedding needs at least one coordinate
            raise ValueError(f"d_target must be >= 1; got {self.d_target}")
