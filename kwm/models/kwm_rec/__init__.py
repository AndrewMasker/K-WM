"""Reconstruction-grounded K-WM model package (``model=kwm_rec``)."""

from kwm.models.kwm_core import (
    CoreLossConfig,
    Corrector,
    CorrectorConfig,
    FilterRollout,
    K_NORMS,
    KWMBase,
    KWMBelief,
    KWMCoreConfig,
    PerceptionConfig,
    PerceptionReadout,
    Predictor,
    PredictorConfig,
    ProprioReadout,
    ProprioReadoutConfig,
    SphericalNorm,
    make_K_norm,
)

from .config import DecoderConfig, KWMRecConfig, RecLossConfig
from .decoder import Decoder
from .model import KWMRec, build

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
    "KWMRec",
    "KWMRecConfig",
    "PerceptionConfig",
    "PerceptionReadout",
    "Predictor",
    "PredictorConfig",
    "ProprioReadout",
    "ProprioReadoutConfig",
    "RecLossConfig",
    "SphericalNorm",
    "build",
    "make_K_norm",
]
