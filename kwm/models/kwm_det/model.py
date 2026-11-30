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

from .config import DinoWMConfig
from .encoder import DinoV2Encoder