"""Deterministic K-WM's settings: the one place each setting and its default is written.

Shared state, observation and action dimensions live on ``KWMDetConfig`` so
each value is defined once. Module-specific settings live in nested dataclasses
so fields do not need per-module suffixes:

- ``PerceptionConfig``: ``cfg.perception`` (perception.py, embeddings.py)
- ``PredictorConfig``:  ``cfg.predictor``  (predictor.py)
- ``CorrectorConfig``:  ``cfg.corrector``  (corrector.py)
- ``DecoderConfig``:    ``cfg.decoder``    (decoder.py)
- ``LossConfig``:       ``cfg.loss``       (model.py)

Hydra and ``KWMDet.from_config(...)`` merge nested dicts and dotted overrides
(e.g. ``model.predictor.depth=4``, ``model.corrector.n_heads=4``) onto
``KWMDetConfig``, so unknown keys or wrong types inside any sub-config fail
at startup.

Kept free of torch so the config schemas can load without the model code.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
    dropout: float = 0.0                # dropout for the predictor during training


@dataclass
class CorrectorConfig:
    """Correction model C's transformer head (corrector.py)."""

    depth: int = 6                      # depth of the corrector's transformer
    n_heads: int = 8                    # attention heads for the corrector; must divide d_K
    hidden_ratio: float = 4.0           # MLP expansion factor inside the corrector's transformer
    dropout: float = 0.0                # dropout for the corrector during training


@dataclass
class DecoderConfig:
    """Observation decoder D (decoder.py)."""

    d_dec: int = 256                    # query token width inside the decoder; must be divisible by n_heads
    depth: int = 2                      # depth of the decoder's cross-attention transformer
    n_heads: int = 8                    # attention heads for the decoder; must divide d_dec
    d_pos: int = 64                     # width of the visual sin-cos position code; must be divisible by 4
    hidden_ratio: float = 4.0           # MLP expansion factor inside the decoder's transformer
    dropout: float = 0.0                # dropout for the decoder during training
    viz_target_layernorm: bool = True   # whether to use parameter-free layernorm on the visual targets


@dataclass
class LossConfig:
    """Training-loss settings for ``KWMDet.loss`` and ``KWMDet.train_window`` (see docs/det_method_overview.md)."""

    # Windows and patch subsampling
    window_len: int = 21                # frames per training window: n * rollout_steps + 1, so the rollout chunks tile it
    n_rec_patches: int = 64             # visual patches decoded per state for L_rec_viz and L_roll_rec_viz (of n_patches)

    # Open-loop rollouts
    rollout_steps: int = 4              # P steps per open-loop chunk (0 skips Stage 2 open-loop rollouts)
    rollout_stride: int = 1             # frames between chunk starts: 1 starts a chunk at every frame, rollout_steps tiles them

    # Loss weights (each term is multiplied by its l_<term>)
    l_rec_viz: float = 1.0              # L_rec_viz: decoded visual tokens of the corrected states vs. the real frames
    l_rec_proprio: float = 1.0          # L_rec_proprio: decoded proprio of the corrected states vs. the measured proprio
    l_dyn: float = .5                   # L_dyn: P's prediction K_hat vs. C's corrected K (trains P)
    l_rep: float = .1                   # L_rep: C's corrected K vs. P's prediction K_hat (keeps C's corrections small)
    l_var: float = 1.0                  # L_var: floor on the across-batch std of K and z_obs
    l_roll_match: float = .1            # L_roll_match: open-loop K_hats vs. the closed-loop Ks at the same steps
    l_roll_rec_viz: float = .1          # L_roll_rec_viz: decoded visual tokens of the open-loop states vs. the real frames
    l_roll_rec_proprio: float = .1      # L_roll_rec_proprio: decoded proprio of the open-loop states vs. the measured proprio

    # Floors
    tau: float = .01                    # free distance: L_dyn, L_rep and L_roll_match do not penalize distances below this
    # RMSNorm/LayerNorm pin per-token RMS to 1, so 1.0 sits at the ceiling and penalizes shared non-zero means.
    # Scale by 1 / sqrt(d_K) if ablating sphericalnorm.
    gamma_var: float = 0.5              # std that L_var asks of every position of K and z_obs, across the batch

    def __post_init__(self) -> None:
        """Reject invalid window, rollout, patch-count and floor settings at startup."""
        if self.window_len < 2:                                        # closed loop needs at least one predict/correct transition
            raise ValueError(f"loss.window_len must be >= 2; got {self.window_len}")
        if self.n_rec_patches < 1:                                     # L_rec_viz must decode at least one patch
            raise ValueError(f"loss.n_rec_patches must be >= 1; got {self.n_rec_patches}")
        if self.rollout_steps < 0:                                     # 0 disables open-loop rollouts; negatives are invalid
            raise ValueError(f"loss.rollout_steps must be >= 0; got {self.rollout_steps}")
        if self.rollout_steps > 0 and self.window_len <= self.rollout_steps:  # leaves zero open-loop chunks -> NaN loss
            raise ValueError(f"loss.window_len ({self.window_len}) must be > loss.rollout_steps ({self.rollout_steps})")
        if self.rollout_stride < 1:                                    # torch.arange requires a positive step
            raise ValueError(f"loss.rollout_stride must be >= 1; got {self.rollout_stride}")
        if self.tau < 0:                                               # squared distance is non-negative
            raise ValueError(f"loss.tau must be >= 0; got {self.tau}")
        if self.gamma_var < 0:                                         # standard deviation is non-negative
            raise ValueError(f"loss.gamma_var must be >= 0; got {self.gamma_var}")


@dataclass
class KWMDetConfig:
    """Every deterministic K-WM model setting, with Push-T defaults."""

    # How to build it (read by the registry and KWMDet.from_config, not by the network)
    name: str = "kwm_det"               # the package kwm/registry.py imports (kwm/models/kwm_det/)
    load_encoder: bool = True           # False: no DINOv2, so only cached tokens are accepted

    # Knowledge state K (shared across perception, predictor, corrector and decoder)
    n_K: int = 32                       # number of knowledge tokens in K
    d_K: int = 256                      # width of each knowledge token (divisible by perception/predictor/corrector n_heads)
    K_norm: str = "rmsnorm"             # idempotent norm on updated K: layernorm | rmsnorm | sphericalnorm

    init_belief_steps: int = 3          # number of times to refine the randomly generated starting K

    # Observations and actions (shared across submodules)
    n_patches: int = 196                # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384               # DINOv2 ViT-S/14 width
    action_dim: int = 2                 # one env action (pusher delta)
    frameskip: int = 5                  # env actions per model step
    proprio_dim: int = 4                # agent position and velocity
    img_size: int = 224                 # frames arrive at this size; DINOv2 then sees 196 px
    encoder: str = "dinov2_vits14"      # torch.hub name of the frozen encoder

    # Submodule architectures (nested dataclasses: model.<part>.<field>)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    corrector: CorrectorConfig = field(default_factory=CorrectorConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    loss: LossConfig = field(default_factory=LossConfig)

    # Optimizers (read by configure_optimizers)
    lr: float = 5e-4

    def __post_init__(self) -> None:
        """Reject invalid knowledge-state counts and cross-field mismatches at startup."""
        if self.n_K < 1:                                               # K must hold at least one token
            raise ValueError(f"n_K must be >= 1; got {self.n_K}")
        if self.init_belief_steps < 1:                                 # K_0 must run C on O_0 at least once
            raise ValueError(f"init_belief_steps must be >= 1; got {self.init_belief_steps}")
        if self.loss.n_rec_patches > self.n_patches:                   # cannot sample more distinct patches than exist
            raise ValueError(f"loss.n_rec_patches ({self.loss.n_rec_patches}) must be <= n_patches ({self.n_patches})")

    @property
    def model_action_dim(self) -> int:
        """Width of one model-step action: frameskip actions concatenated (10)."""
        return self.action_dim * self.frameskip
