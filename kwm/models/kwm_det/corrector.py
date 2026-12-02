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
        self.n_glob = n_glob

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

        self.pair_proj = nn.Linear(2* d_K , d_K)

        self.glob_emb = nn.Parameter(torch.rand(1 , n_glob , d_K) * 0.02)

        self.out_proj = nn.Linear(d_K , d_K)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.norm = make_K_norm(norm)

    def forward(self , K: torch.Tensor , obs: dict , return_attn: bool = False) -> tuple[torch.Tensor , dict[str , torch.Tensor | None]]:
        z_obs , z_glob , attn = self.perception_readout(obs , K , return_attn)
        K_tokens = self.pair_proj(torch.cat([K , z_obs] , dim=-1))
        glob_tokens = z_glob + self.glob_emb
        x = torch.cat([K_tokens , glob_tokens] , dim=1)
        x = self.transformer(x)
        x = self.out_proj(x)
        delta_K = x.split([K.shape[1] , self.n_glob])
        K = self.norm(K + delta_K)

        z = {"z_obs": z_obs , "z_glob": z_glob , "attn": attn}
        
        return K , z
