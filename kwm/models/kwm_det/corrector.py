from __future__ import annotations

import torch
from torch import nn

from .blocks import Transformer
from .embeddings import Vec2TokensEmbedding
from .norms import make_K_norm
from .perception import PerceptionReadout

class Corrector(nn.Module):
    def __init__(self , * , d_obs: int , n_glob: int , d_K: int , n_heads_perception: int ,
                 n_patches: int , d_pos: int , d_viz: int , n_proprio: int , d_proprio: int ,
                 depth: int , n_heads_corrector: int , norm: str ,
                 hidden_ratio_corrector: float = 4.0 , dropout: float = 0.0):
        super().__init__()
        self.perception_readout = PerceptionReadout(
            d_obs     = d_obs ,
            n_glob    = n_glob ,
            d_K       = d_K ,
            n_heads   = n_heads_perception ,
            n_patches = n_patches ,
            d_pos     = d_pos ,
            d_viz     = d_viz ,
            n_proprio = n_proprio ,
            d_proprio = d_proprio ,
        )
        self.transformer = Transformer(dim=d_K , depth=depth , n_heads=n_heads_corrector , 
                                       norm=norm , hidden_ratio=hidden_ratio_corrector , dropout=dropout)