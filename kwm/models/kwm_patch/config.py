"""Patch-decoding K-WM settings (``kwm_patch``): the one place each setting and default is written.

Inherits the shared filter settings from ``KWMCoreConfig`` and ``CoreLossConfig``
(``kwm/models/kwm_core/config.py``) and adds the multimodal observation decoder
heads (visual patch head ``Decoder`` and proprioception head ``ProprioReadout``)
and their observation-decoding loss fields:

- ``ProprioReadoutConfig``: ``cfg.proprio_readout`` (proprio.py, D_prop)
- ``DecoderConfig``:        ``cfg.decoder``         (decoder.py, D_vis)
- ``PatchLossConfig``:      ``cfg.loss``            (extends ``CoreLossConfig`` with visual patch and proprio MSE weights)
- ``KWMPatchConfig``:       top-level ``model=kwm_patch`` schema (``kwm_patch_schema``)

Hydra and ``KWMPatch.from_config(...)`` merge nested dicts and dotted overrides
(e.g. ``model.decoder.depth=3``, ``model.proprio_readout.d_prop=64``,
``model.loss.n_rec_patches=32``) onto ``KWMPatchConfig``, so unknown keys or
wrong types inside any sub-config fail at startup.

Kept free of torch so Hydra schemas load without importing PyTorch or model code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from kwm.models.kwm_core.config import CoreLossConfig, KWMCoreConfig


@dataclass
class ProprioReadoutConfig:
    """Proprioception decoder head D_prop on K (proprio.py)."""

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
class DecoderConfig:
    """Visual patch decoder head D_vis (decoder.py)."""

    d_dec: int = 256                    # query token width inside the decoder; must be divisible by n_heads
    depth: int = 2                      # depth of the decoder's cross-attention transformer
    n_heads: int = 8                    # attention heads for the decoder; must divide d_dec
    d_pos: int = 64                     # width of the visual sin-cos position code; must be divisible by 4
    hidden_ratio: float = 4.0           # MLP expansion factor inside the decoder's transformer
    dropout: float = 0.1                # dropout for the decoder during training (matches DINO-WM / LeWM)
    viz_target_layernorm: bool = True   # whether to use parameter-free layernorm on the visual targets
    n_plan_patches: Optional[int] = None  # visual patches scored in goal_cost (None = all n_patches, e.g. 64 for subset ablation)

    def __post_init__(self) -> None:
        """Reject invalid dropout rates and non-positive planning patch counts at startup."""
        if not 0.0 <= self.dropout < 1.0:                              # PyTorch Dropout requires [0, 1)
            raise ValueError(f"decoder.dropout must be in [0, 1); got {self.dropout}")
        if self.n_plan_patches is not None and self.n_plan_patches < 1:  # planning must score at least one patch
            raise ValueError(f"decoder.n_plan_patches must be >= 1 or None; got {self.n_plan_patches}")


@dataclass
class PatchLossConfig(CoreLossConfig):
    """Training-loss settings for ``KWMPatch.loss`` (extends ``CoreLossConfig`` with visual patch and proprio terms)."""

    # Patch subsampling
    n_rec_patches: int = 64             # visual patches decoded per state for L_rec_viz and L_roll_rec_viz (of n_patches)

    # Multimodal decoder loss weights (each term is multiplied by its l_<term>)
    l_rec_viz: float = 1.0              # L_rec_viz: decoded visual tokens of the corrected states vs. the real frames
    l_prop: float = 0.1                 # L_prop: proprio readout of the corrected states vs. measured proprio (scaled for 4 dims vs. visual patches; 0 disables)
    l_roll_rec_viz: float = 0.5         # L_roll_rec_viz: decoded visual tokens of the open-loop states vs. the real frames (matches l_roll_match)
    l_roll_prop: float = 0.05           # L_roll_prop: proprio readout of the open-loop states vs. real proprio

    def __post_init__(self) -> None:
        """Validate inherited core loss settings plus ``n_rec_patches``."""
        super().__post_init__()
        if self.n_rec_patches < 1:                                     # L_rec_viz must decode at least one patch
            raise ValueError(f"loss.n_rec_patches must be >= 1; got {self.n_rec_patches}")


@dataclass
class KWMPatchConfig(KWMCoreConfig):
    """Every patch-decoding K-WM setting, with Push-T defaults."""

    # How to build it (read by the registry and KWMPatch.from_config, not by the network)
    name: str = "kwm_patch"             # the package kwm/registry.py imports (kwm/models/kwm_patch/)

    # Multimodal observation decoder heads (D_prop + D_vis) and full training-loss config
    proprio_readout: ProprioReadoutConfig = field(default_factory=ProprioReadoutConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    loss: PatchLossConfig = field(default_factory=PatchLossConfig)

    def __post_init__(self) -> None:
        """Validate inherited core counts plus the visual patch subsampling bounds."""
        super().__post_init__()
        if self.loss.n_rec_patches > self.n_patches:                   # cannot sample more distinct patches than exist
            raise ValueError(f"loss.n_rec_patches ({self.loss.n_rec_patches}) must be <= n_patches ({self.n_patches})")
        if self.decoder.n_plan_patches is not None and self.decoder.n_plan_patches > self.n_patches:
            raise ValueError(
                f"decoder.n_plan_patches ({self.decoder.n_plan_patches}) must be <= n_patches ({self.n_patches})"
            )
