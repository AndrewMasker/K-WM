"""Shared K-WM filter building blocks (library package — intentionally has no ``build()``).

Runnable K-WM variants (such as ``kwm.models.kwm_patch``) import the shared
filter, config bases, embeddings, encoder, norms, and proprioception readout
from here. Because this package does not export ``build``, ``kwm/registry.py``
rejects ``model.name=kwm_core``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .config import (
    CoreLossConfig,
    CorrectorConfig,
    KWMCoreConfig,
    PerceptionConfig,
    PredictorConfig,
    ProprioReadoutConfig,
)

if TYPE_CHECKING:
    from .base import FilterRollout, KWMBase, KWMBelief
    from .blocks import MultiHeadAttention, Transformer, TransformerBlock, TransformerMLP, make_2d_sincos, mark_cudagraph_step
    from .corrector import Corrector
    from .embeddings import PatchPositionEmbedding, Vec2TokensEmbedding, VisualEmbedding
    from .encoder import DinoV2Encoder
    from .norms import K_NORMS, K_coord_scale, K_dist_tau, K_noise_sigma, K_var_gamma, SphericalNorm, make_K_norm
    from .perception import PerceptionReadout
    from .predictor import Predictor
    from .proprio import ProprioReadout

_LAZY_EXPORTS: dict[str, str] = {
    "FilterRollout": ".base",
    "KWMBase": ".base",
    "KWMBelief": ".base",
    "MultiHeadAttention": ".blocks",
    "Transformer": ".blocks",
    "TransformerBlock": ".blocks",
    "TransformerMLP": ".blocks",
    "make_2d_sincos": ".blocks",
    "mark_cudagraph_step": ".blocks",
    "Corrector": ".corrector",
    "PatchPositionEmbedding": ".embeddings",
    "Vec2TokensEmbedding": ".embeddings",
    "VisualEmbedding": ".embeddings",
    "DinoV2Encoder": ".encoder",
    "K_NORMS": ".norms",
    "K_coord_scale": ".norms",
    "K_dist_tau": ".norms",
    "K_noise_sigma": ".norms",
    "K_var_gamma": ".norms",
    "SphericalNorm": ".norms",
    "make_K_norm": ".norms",
    "PerceptionReadout": ".perception",
    "Predictor": ".predictor",
    "ProprioReadout": ".proprio",
}

__all__ = [
    "CoreLossConfig",
    "Corrector",
    "CorrectorConfig",
    "DinoV2Encoder",
    "FilterRollout",
    "K_NORMS",
    "K_coord_scale",
    "K_dist_tau",
    "K_noise_sigma",
    "K_var_gamma",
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
    "mark_cudagraph_step",
]


def __getattr__(name: str):
    """Lazily import torch-dependent symbols so ``kwm.models.kwm_core.config`` stays torch-free."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name, __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
