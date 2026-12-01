from __future__ import annotations

import math

import torch
from torch import nn
from .embeddings import Vec2TokensEmbedding
from .blocks import Transformer

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_emb = Vec2TokensEmbedding()
        self.transformer = Transformer()
        #some way of choosing self.norm based on config
        self.norm = lambda x: x

    def forward(self , K , a): # K , a -> K_hat
        A = self.action_emb(a)
        x = torch.cat([K , a] , dim=1)
        x = self.transformer(x)
        delta_K , a_part = torch.split([K.shape[1] , -1] , dim=1)
        return self.norm(K + delta_K)
