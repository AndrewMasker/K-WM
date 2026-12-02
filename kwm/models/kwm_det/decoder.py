from __future__ import annotations

import torch
from torch import nn

from .blocks import Transformer
from .embeddings import PatchPositionEmbedding

class Decoder(nn.Module):
    def __init__(self , * , d_dec: int , depth: int , n_heads: int , d_K: int , n_patches: int , d_pos: int , d_viz: int , d_proprio: int ,
                 hidden_ratio: float = 4.0 , dropout: float = 0.0):
        super().__init__()
        self.n_patches = n_patches

        self.transformer = Transformer(dim=d_dec , depth=depth , n_heads=n_heads , 
                                       d_x_kv=d_K , hidden_ratio=hidden_ratio , dropout=dropout)
        
        self.visual_emb = PatchPositionEmbedding(d_out=d_dec , n_patches=n_patches , d_pos=d_pos)
        self.proprio_emb = nn.Parameter(torch.randn(1 , 1 , d_dec) * .02)

        self.visual_head = nn.Linear(d_dec , d_viz)
        self.proprio_head = nn.Linear(d_dec , d_proprio)

    def forward(self , K):
        x_q = torch.cat([self.visual_emb() , self.proprio_emb] , dim=1).expand(K.shape[0] , -1 , -1)
        y = self.transformer(x_q=x_q , x_kv=K)
        o_visual , o_proprio = y.split([self.n_patches , 1] , dim=1)

        o_visual = self.visual_head(o_visual)
        o_proprio = self.proprio_head(o_proprio.squeeze(1))

        return {"visual": o_visual , "proprio": o_proprio}