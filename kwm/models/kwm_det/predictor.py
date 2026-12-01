from __future__ import annotations

import torch
from torch import nn

from .blocks import Transformer
from .embeddings import Vec2TokensEmbedding

class Predictor(nn.Module):
    def __init__(self):
        