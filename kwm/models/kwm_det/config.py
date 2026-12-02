"""Deterministic K-WM's settings: the one place each setting and its default is written.

Shared state, observation and action dimensions live on ``KWMDetConfig`` so
each value is defined once. Module-specific settings live in nested dataclasses
so fields do not need per-module suffixes:

- ``PerceptionConfig``: ``cfg.perception`` (perception.py, embeddings.py)
- ``PredictorConfig``:  ``cfg.predictor``  (predictor.py)
- ``CorrectorConfig``:  ``cfg.corrector``  (corrector.py)
- ``DecoderConfig``:    ``cfg.decoder``    (decoder.py)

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

    # Optimizers (read by configure_optimizers)
    predictor_lr: float = 5e-4
    action_encoder_lr: float = 5e-4

    @property
    def model_action_dim(self) -> int:
        """Width of one model-step action: frameskip actions concatenated (10)."""
        return self.action_dim * self.frameskip
