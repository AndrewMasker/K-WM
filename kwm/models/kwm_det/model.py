from __future__ import annotations

import pickle
import types as _pytypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import KWMDetConfig
from .encoder import DinoV2Encoder

@dataclass
class KWMDetBelief:
    """K-WM-Det's "Belief": the latest frames of 404-dim patch tokens.

    K: (b, n_tokens, token_dim).

    ``extras`` is unused by DINO-WM; it is a place for a caller to hang extra
    per-belief data without changing the class.
    """

    K: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)
    