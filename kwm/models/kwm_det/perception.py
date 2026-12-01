import torch
from torch import nn

import math

from .blocks import make_2d_sincos , MultiHeadAttention

class PerceptionReadout(nn.Module):
    def __init__(self , d_obs: int , n_glob: int , d_K: int , n_heads: int , visual_args: dict , proprio_args: dict):
        super().__init__()
        self.n_glob = n_glob
        
        n_patches = visual_args["n_patches"]
        d_pos     = visual_args["d_pos"]
        d_viz     = visual_args["d_viz"]
        n_proprio = proprio_args["n_proprio"]
        d_proprio = proprio_args["d_proprio"]

        self.visual_embedding = VisualEmbedding(n_patches , d_obs , d_pos , d_viz) # (B , n_viz , d_viz) -> (B , n_viz , d_obs)
        self.proprio_embedding = ProprioEmbedding(d_obs , n_proprio , d_proprio) # (B , d_proprio) -> (B , n_proprio , d_obs)

        self.attention = MultiHeadAttention(d_K , d_obs , d_K , n_heads)

        self.x_q_glob = nn.Parameter(torch.randn(1 , n_glob , d_K) * .02)

    def forward(self , obs: dict , K: torch.Tensor , return_attn: bool = False) -> tuple[torch.Tensor , torch.Tensor , torch.Tensor | None]:
        o_visual = self.visual_embedding(obs["visual"]) # (B , n_viz , d_viz) -> (B , n_viz , d_obs)
        o_proprio = self.proprio_embedding(obs["proprio"]) # (B , d_proprio) -> (B , n_proprio , d_obs)
        x_kv = torch.cat([o_visual , o_proprio] , dim=1) # (B , n_viz + n_proprio , d_obs)

        x_q_glob = self.x_q_glob.expand(K.shape[0] , -1 , -1)
        x_q = torch.cat([K , x_q_glob] , dim=1) # (B , n_K + n_glob , d_K)

        z , attn = self.attention(x_q , x_kv , return_attn)
        z_obs , z_glob = z.split([K.shape[1] , self.n_glob] , dim=1)

        return z_obs , z_glob , attn

class VisualEmbedding(nn.Module):
    def __init__(self , n_patches: int , d_obs: int , d_pos: int , d_viz: int):
        super().__init__()
        grid_size = int(math.isqrt(n_patches))
        if grid_size**2 != n_patches:
            raise ValueError(f"n_patches must be a square number. Got {n_patches}")
        self.register_buffer("pos_2d" , make_2d_sincos(grid_size , grid_size , d_pos))

        self.pos_proj = nn.Linear(d_pos , d_obs) # (B , n_viz=n_pos , d_pos) -> (B , n_viz=n_pos , d_obs)
        self.viz_proj = nn.Linear(d_viz , d_obs) # (B , n_viz , d_viz) -> (B , n_viz , d_obs)

        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_obs) * .02)

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        return self.viz_proj(x) + self.pos_proj(self.pos_2d) + self.mod_emb

class ProprioEmbedding(nn.Module):
    def __init__(self , d_obs: int , n_proprio: int , d_proprio: int):
        super().__init__()
        self.d_obs = d_obs
        self.n_proprio = n_proprio

        self.mod_emb = nn.Parameter(torch.randn(1 , 1 , d_obs) * .02)

        self.proprio_proj_stacked = nn.Linear(d_proprio , d_obs * n_proprio) # (B , d_proprio) -> (B , n_proprio * d_obs)
        # Later step will do (B , d_proprio) -> (B , n_proprio , d_obs)

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        return self.proprio_proj_stacked(x).reshape(x.shape[0] , self.n_proprio , self.d_obs) + self.mod_emb