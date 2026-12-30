"""Shared K-WM filter configuration dataclasses (single source of truth for kwm_core).

All runnable K-WM model variants (``kwm_patch``, ``kwm_lp``) inherit their
filter and proprioception-readout settings from ``KWMCoreConfig`` and their
core training-loss settings from ``CoreLossConfig``, adding only their own
visual grounding head(s) and loss keys:

- ``PerceptionConfig``:     ``cfg.perception``      (perception.py, embeddings.py)
- ``PredictorConfig``:      ``cfg.predictor``       (predictor.py)
- ``CorrectorConfig``:      ``cfg.corrector``       (corrector.py)
- ``ProprioReadoutConfig``: ``cfg.proprio_readout`` (proprio.py)
- ``CoreLossConfig``:       base for each model's ``cfg.loss`` (base.py)

``KWMCoreConfig`` deliberately omits ``name`` and ``loss`` so each concrete
model dataclass declares them once with its own exact type (no field-type
overrides in OmegaConf structured configs).

Kept free of torch so Hydra schemas load without importing PyTorch or model code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from kwm.config.schema import LR_SCHEDULES


@dataclass
class PerceptionConfig:
    """Perception readout R and its observation embeddings (perception.py, embeddings.py)."""

    d_obs: int = 384                    # width of the shared observation tokens the readout attends over
    n_glob: int = 8                     # global query tokens, independent of the knowledge tokens
    n_heads: int = 8                    # attention heads in the readout; must divide d_K
    d_pos: int = 64                     # width of the visual sin-cos position code; must be divisible by 4
    n_proprio: int = 4                  # tokens the agent state is split into for the readout


@dataclass
class PredictorConfig:
    """Prediction model P and its action embedding (predictor.py)."""

    n_A: int = 2                        # number of action tokens to project to
    depth: int = 6                      # depth of the predictor's transformer
    n_heads: int = 8                    # attention heads for the predictor; must divide d_K
    hidden_ratio: float = 4.0           # MLP expansion factor inside the predictor's transformer
    dropout: float = 0.1                # dropout for the predictor during training (matches DINO-WM / LeWM)
    noise_scale: float = 0.02           # train-time Gaussian noise scale before K_norm (fraction of per-dim token scale; 0 disables)

    def __post_init__(self) -> None:
        """Reject invalid dropout rates and negative noise scales at startup."""
        if not 0.0 <= self.dropout < 1.0:                            # PyTorch Dropout requires [0, 1)
            raise ValueError(f"predictor.dropout must be in [0, 1); got {self.dropout}")
        if self.noise_scale < 0:                                     # noise std is non-negative
            raise ValueError(f"predictor.noise_scale must be >= 0; got {self.noise_scale}")


@dataclass
class CorrectorConfig:
    """Correction model C's transformer head (corrector.py)."""

    depth: int = 6                      # depth of the corrector's transformer
    n_heads: int = 8                    # attention heads for the corrector; must divide d_K
    hidden_ratio: float = 4.0           # MLP expansion factor inside the corrector's transformer
    dropout: float = 0.1                # dropout for the corrector during training (matches DINO-WM / LeWM)
    noise_scale: float = 0.05           # train-time Gaussian noise scale before K_norm (turns L_rep into an information price; 0 disables)

    def __post_init__(self) -> None:
        """Reject invalid dropout rates and negative noise scales at startup."""
        if not 0.0 <= self.dropout < 1.0:                            # PyTorch Dropout requires [0, 1)
            raise ValueError(f"corrector.dropout must be in [0, 1); got {self.dropout}")
        if self.noise_scale < 0:                                     # noise std is non-negative
            raise ValueError(f"corrector.noise_scale must be >= 0; got {self.noise_scale}")


@dataclass
class ProprioReadoutConfig:
    """Shared proprioception readout head D_prop on K (proprio.py)."""

    d_prop: int = 128                   # query token width inside the readout; must be divisible by n_heads
    depth: int = 1                      # depth of the readout's cross-attention transformer
    n_heads: int = 4                    # attention heads for the readout; must divide d_prop
    hidden_ratio: float = 4.0           # MLP expansion factor inside the readout's transformer
    dropout: float = 0.1                # dropout for the readout during training

    def __post_init__(self) -> None:
        """Reject invalid dropout rates at startup."""
        if not 0.0 <= self.dropout < 1.0:                            # PyTorch Dropout requires [0, 1)
            raise ValueError(f"proprio_readout.dropout must be in [0, 1); got {self.dropout}")


@dataclass
class CoreLossConfig:
    """Shared filter and proprioception loss settings for ``KWMBase._run_filter_losses`` (see docs/method_overview.md)."""

    # Windows and open-loop rollouts
    window_len: int = 11                # frames per training window: 2 * rollout_steps + 1 (55 env steps; fits >= 100-step Push-T episodes)
    rollout_steps: int = 5              # P steps per open-loop chunk (matches Push-T planning horizon = 5; 0 skips Stage 2)
    rollout_stride: int = 1             # frames between chunk starts: 1 starts a chunk at every frame, rollout_steps tiles them
    detach_rollout_start: bool = True   # True: detach K_start before Stage 2 rollouts (P only); False: flow Stage 2 grads into C and K_0

    # Loss weights (each term is multiplied by its l_<term>)
    l_prop: float = 0.1                 # L_prop: proprio readout of the corrected states vs. measured proprio (scaled for 4 dims vs. visual; 0 disables)
    l_dyn: float = 0.5                  # L_dyn: P's prediction K_hat vs. C's corrected K (DreamerV3 5:1 balance against l_rep)
    l_rep: float = 0.1                  # L_rep: C's corrected K vs. P's prediction K_hat (keeps C's corrections small)
    l_var: float = 0.1                  # L_var: gentle collapse backstop on the across-batch std of K and z_obs
    l_roll_match: float = 0.5           # L_roll_match: open-loop K_hats vs. closed-loop Ks at matching steps (matches l_dyn, PlaNet overshooting)
    l_roll_prop: float = 0.05           # L_roll_prop: proprio readout of the open-loop states vs. real proprio

    # Floors (dimensionless in unit-RMS token coordinates; scaled automatically by K_norm via norms.py)
    tau: float = 1e-3                   # free distance: RMS ~0.032 across all tokens (< corrector.noise_scale); scaled by K_coord_scale^2
    # RMSNorm/LayerNorm pin per-token RMS to 1, so 1.0 sits at the ceiling and penalizes shared non-zero means;
    # scaled automatically by K_coord_scale (1 / sqrt(d_K) under sphericalnorm).
    gamma_var: float = 0.5              # std that L_var asks of every position of K and z_obs, across the batch

    def __post_init__(self) -> None:
        """Reject invalid window, rollout, weight, and floor settings at startup."""
        if self.window_len < 2:                                        # closed loop needs at least one transition
            raise ValueError(f"loss.window_len must be >= 2; got {self.window_len}")
        if self.rollout_steps < 0:                                     # 0 disables open-loop rollouts; negatives are invalid
            raise ValueError(f"loss.rollout_steps must be >= 0; got {self.rollout_steps}")
        if self.rollout_steps > 0 and self.window_len <= self.rollout_steps:  # leaves zero open-loop chunks -> NaN loss
            raise ValueError(f"loss.window_len ({self.window_len}) must be > loss.rollout_steps ({self.rollout_steps})")
        if self.rollout_stride < 1:                                    # torch.arange requires a positive step
            raise ValueError(f"loss.rollout_stride must be >= 1; got {self.rollout_stride}")
        if self.l_prop < 0:                                            # loss weights are non-negative
            raise ValueError(f"loss.l_prop must be >= 0; got {self.l_prop}")
        if self.l_roll_prop < 0:                                       # loss weights are non-negative
            raise ValueError(f"loss.l_roll_prop must be >= 0; got {self.l_roll_prop}")
        if self.tau < 0:                                               # squared distance is non-negative
            raise ValueError(f"loss.tau must be >= 0; got {self.tau}")
        if self.gamma_var < 0:                                         # standard deviation is non-negative
            raise ValueError(f"loss.gamma_var must be >= 0; got {self.gamma_var}")


@dataclass
class KWMCoreConfig:
    """Shared K-WM filter settings inherited by every concrete K-WM model config, with Push-T defaults."""

    # How to build the frozen visual backbone (read by KWMBase.__init__, not by the network)
    load_encoder: bool = True           # False: no DINOv2, so only cached tokens are accepted

    # Knowledge state K (shared across perception, predictor, corrector, proprio readout and visual grounding heads)
    n_K: int = 32                       # number of knowledge tokens in K
    d_K: int = 256                      # width of each knowledge token (divisible by perception/predictor/corrector n_heads)
    K_norm: str = "rmsnorm"             # idempotent norm on updated K: layernorm | rmsnorm | sphericalnorm
    qk_norm: bool = True                # per-head RMSNorm on Q and K inside attention (prevents logit explosion in long BPTT)

    init_belief_steps: int = 3          # number of times to refine the randomly generated starting K

    # Observations and actions (shared across submodules)
    n_patches: int = 196                # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384               # DINOv2 ViT-S/14 width
    action_dim: int = 2                 # one env action (pusher delta)
    frameskip: int = 5                  # env actions per model step
    proprio_dim: int = 4                # agent position and velocity
    img_size: int = 224                 # frames arrive at this size; DINOv2 then sees 196 px
    encoder: str = "dinov2_vits14"      # torch.hub name of the frozen encoder

    # Shared submodule architectures (nested dataclasses: model.<part>.<field>)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    corrector: CorrectorConfig = field(default_factory=CorrectorConfig)
    proprio_readout: ProprioReadoutConfig = field(default_factory=ProprioReadoutConfig)

    # Optimization (read by configure_optimizers and optimization_settings in base.py)
    lr: float = 1e-4                    # peak AdamW learning rate (LpWM / recurrent transformer BPTT stability)
    weight_decay: float = 1e-2          # AdamW weight decay on linear/conv weights only (biases, norms and embeddings get 0)
    grad_clip: Optional[float] = 1.0    # max global L2 gradient norm (LeWM / ViT; null disables)
    warmup_steps: int = 1000            # linear LR warmup steps (DreamerV3; 0 disables)
    lr_schedule: str = "cosine"         # constant | cosine (LeWM / ViT cosine decay to 0 after warmup)

    def __post_init__(self) -> None:
        """Reject invalid knowledge-state counts and optimization settings at startup."""
        if self.n_K < 1:                                               # K must hold at least one token
            raise ValueError(f"n_K must be >= 1; got {self.n_K}")
        if self.init_belief_steps < 1:                                 # K_0 must run C on O_0 at least once
            raise ValueError(f"init_belief_steps must be >= 1; got {self.init_belief_steps}")
        if self.lr <= 0:                                               # learning rate must be strictly positive
            raise ValueError(f"lr must be > 0; got {self.lr}")
        if self.weight_decay < 0:                                      # weight decay is non-negative
            raise ValueError(f"weight_decay must be >= 0; got {self.weight_decay}")
        if self.grad_clip is not None and self.grad_clip <= 0:         # max grad norm must be positive when enabled
            raise ValueError(f"grad_clip must be > 0 or None; got {self.grad_clip}")
        if self.warmup_steps < 0:                                      # warmup count is non-negative
            raise ValueError(f"warmup_steps must be >= 0; got {self.warmup_steps}")
        if self.lr_schedule not in LR_SCHEDULES:                       # fail loudly on unknown schedule names
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}; got {self.lr_schedule!r}")

    @property
    def model_action_dim(self) -> int:
        """Width of one model-step action: frameskip actions concatenated (10)."""
        return self.action_dim * self.frameskip
