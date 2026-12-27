"""Learned-target Lp K-WM model package (``model=kwm_lp``)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from kwm.models.kwm_core.config import (
    CoreLossConfig,
    CorrectorConfig,
    KWMCoreConfig,
    PerceptionConfig,
    PredictorConfig,
    ProprioReadoutConfig,
)

from .config import (
    KWMLpConfig,
    LpLossConfig,
    ObsHeadConfig,
    RDMREG_PRIORS,
    RDMRegConfig,
    REP_RELU_SURROGATES,
    TargetEncoderConfig,
)

if TYPE_CHECKING:
    from kwm.models.kwm_core import (
        Corrector,
        FilterRollout,
        K_NORMS,
        KWMBase,
        KWMBelief,
        PerceptionReadout,
        Predictor,
        ProprioReadout,
        SphericalNorm,
        make_K_norm,
    )
    from .model import KWMLp, LpGoal, build
    from .obs_head import ObsHead
    from .rdmreg import (
        rdmreg_loss,
        rdmreg_loss_parts,
        rdmreg_quantiles,
        rectified_moments,
        rep_relu,
        resolve_rdmreg_params,
        sample_rdmreg_target,
    )
    from .target_encoder import TargetEncoder

_LAZY_EXPORTS: dict[str, str] = {
    "Corrector": "kwm.models.kwm_core",
    "FilterRollout": "kwm.models.kwm_core",
    "K_NORMS": "kwm.models.kwm_core",
    "KWMBase": "kwm.models.kwm_core",
    "KWMBelief": "kwm.models.kwm_core",
    "PerceptionReadout": "kwm.models.kwm_core",
    "Predictor": "kwm.models.kwm_core",
    "ProprioReadout": "kwm.models.kwm_core",
    "SphericalNorm": "kwm.models.kwm_core",
    "make_K_norm": "kwm.models.kwm_core",
    "KWMLp": ".model",
    "LpGoal": ".model",
    "ObsHead": ".obs_head",
    "TargetEncoder": ".target_encoder",
    "build": ".model",
    "rdmreg_loss": ".rdmreg",
    "rdmreg_loss_parts": ".rdmreg",
    "rdmreg_quantiles": ".rdmreg",
    "rectified_moments": ".rdmreg",
    "rep_relu": ".rdmreg",
    "resolve_rdmreg_params": ".rdmreg",
    "sample_rdmreg_target": ".rdmreg",
}

__all__ = [
    "CoreLossConfig",
    "Corrector",
    "CorrectorConfig",
    "FilterRollout",
    "K_NORMS",
    "KWMBase",
    "KWMBelief",
    "KWMCoreConfig",
    "KWMLp",
    "KWMLpConfig",
    "LpGoal",
    "LpLossConfig",
    "ObsHead",
    "ObsHeadConfig",
    "PerceptionConfig",
    "PerceptionReadout",
    "Predictor",
    "PredictorConfig",
    "ProprioReadout",
    "ProprioReadoutConfig",
    "RDMREG_PRIORS",
    "RDMRegConfig",
    "REP_RELU_SURROGATES",
    "SphericalNorm",
    "TargetEncoder",
    "TargetEncoderConfig",
    "build",
    "make_K_norm",
    "rdmreg_loss",
    "rdmreg_loss_parts",
    "rdmreg_quantiles",
    "rectified_moments",
    "rep_relu",
    "resolve_rdmreg_params",
    "sample_rdmreg_target",
]


def __getattr__(name: str):
    """Lazily import torch-dependent symbols so ``kwm.models.kwm_lp.config`` stays torch-free."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name, __name__ if module_name.startswith(".") else None)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
