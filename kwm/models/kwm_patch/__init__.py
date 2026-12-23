"""Patch-decoding K-WM model package (``model=kwm_patch``)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from kwm.models.kwm_core.config import (
    CoreLossConfig,
    CorrectorConfig,
    KWMCoreConfig,
    PerceptionConfig,
    PredictorConfig,
)

from .config import DecoderConfig, KWMPatchConfig, PatchLossConfig, ProprioReadoutConfig

if TYPE_CHECKING:
    from kwm.models.kwm_core import (
        Corrector,
        FilterRollout,
        K_NORMS,
        KWMBase,
        KWMBelief,
        PerceptionReadout,
        Predictor,
        SphericalNorm,
        make_K_norm,
    )
    from .decoder import Decoder
    from .model import KWMPatch, PatchGoal, build
    from .proprio import ProprioReadout

_LAZY_EXPORTS: dict[str, str] = {
    "Corrector": "kwm.models.kwm_core",
    "FilterRollout": "kwm.models.kwm_core",
    "K_NORMS": "kwm.models.kwm_core",
    "KWMBase": "kwm.models.kwm_core",
    "KWMBelief": "kwm.models.kwm_core",
    "PerceptionReadout": "kwm.models.kwm_core",
    "Predictor": "kwm.models.kwm_core",
    "SphericalNorm": "kwm.models.kwm_core",
    "make_K_norm": "kwm.models.kwm_core",
    "Decoder": ".decoder",
    "KWMPatch": ".model",
    "PatchGoal": ".model",
    "ProprioReadout": ".proprio",
    "build": ".model",
}

__all__ = [
    "CoreLossConfig",
    "Corrector",
    "CorrectorConfig",
    "Decoder",
    "DecoderConfig",
    "FilterRollout",
    "K_NORMS",
    "KWMBase",
    "KWMBelief",
    "KWMCoreConfig",
    "KWMPatch",
    "KWMPatchConfig",
    "PatchGoal",
    "PatchLossConfig",
    "PerceptionConfig",
    "PerceptionReadout",
    "Predictor",
    "PredictorConfig",
    "ProprioReadout",
    "ProprioReadoutConfig",
    "SphericalNorm",
    "build",
    "make_K_norm",
]


def __getattr__(name: str):
    """Lazily import torch-dependent symbols so ``kwm.models.kwm_patch.config`` stays torch-free."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name, __name__ if module_name.startswith(".") else None)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
