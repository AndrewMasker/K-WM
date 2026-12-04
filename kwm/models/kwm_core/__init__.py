"""Shared K-WM filter building blocks (library package — intentionally has no ``build()``).

Runnable K-WM variants (such as ``kwm.models.kwm_patch``) import the shared
filter, config bases, embeddings, encoder, norms, and proprioception readout
from here. Because this package does not export ``build``, ``kwm/registry.py``
rejects ``model.name=kwm_core``.
"""

from .base import FilterRollout, KWMBase, KWMBelief
from .blocks import MultiHeadAttention, Transformer, TransformerBlock, TransformerMLP, make_2d_sincos
from .config import (
    CoreLossConfig,
    CorrectorConfig,
    KWMCoreConfig,
    PerceptionConfig,
    PredictorConfig,
    ProprioReadoutConfig,
)
from .corrector import Corrector
from .embeddings import PatchPositionEmbedding, Vec2TokensEmbedding, VisualEmbedding
from .encoder import DinoV2Encoder
from .norms import K_NORMS, K_noise_sigma, SphericalNorm, make_K_norm
from .perception import PerceptionReadout
from .predictor import Predictor
from .proprio import ProprioReadout

__all__ = [
    "CoreLossConfig",
    "Corrector",
    "CorrectorConfig",
    "DinoV2Encoder",
    "FilterRollout",
    "K_NORMS",
    "K_noise_sigma",
    "KWMBase",
    "KWMBelief",
    "KWMCoreConfig",
    "MultiHeadAttention",
    "PatchPositionEmbedding",
    "PerceptionConfig",
    "PerceptionReadout",
    "Predictor",
    "PredictorConfig",
    "ProprioReadout",
    "ProprioReadoutConfig",
    "SphericalNorm",
    "Transformer",
    "TransformerBlock",
    "TransformerMLP",
    "Vec2TokensEmbedding",
    "VisualEmbedding",
    "make_2d_sincos",
    "make_K_norm",
]
