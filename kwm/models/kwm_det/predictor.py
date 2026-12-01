from __future__ import annotations

import math

import torch
from torch import nn
from .embeddings import Vec2TokensEmbedding
from .blocks import Transformer

class Predictor(nn.Module):
    def __init__(self , d_A: int , n_A: int , d_a: int , d_K: int , n_heads: int):
        super().__init__()
        self.n_A = n_A

        self.action_emb = Vec2TokensEmbedding(d_token=d_A , n_tokens=n_A , d_vec=d_a)
        self.transformer = Transformer(dim=d_K , n_heads=n_heads)

        self.out_proj = nn.Linear(d_K , d_K) # This is to zero initialize the Predictor
        nn.init.zeros_(self.out_proj.weight)
        nn.init_zeros_(self.out_proj.bias)

        #some way of choosing self.norm based on config
        self.norm = lambda x: x

    def forward(self , K , a): # K , a -> K_hat
        A = self.action_emb(a)
        x = torch.cat([K , A] , dim=1)
        x = self.transformer(x)
        delta_K , _ = x.split([K.shape[1] , self.n_A] , dim=1)
        return self.norm(K + delta_K)
