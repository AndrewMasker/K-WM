# Should only use idempotent norms

import torch
import torch.functional as F
from torch import nn

class SphericalNorm(nn.module):
    def __init__(self):
        super().__init__()
    def forward(self , x):
        F.normalize(x , p=2 , dim=-1)

def make_K_norm(name: str , d_K: int) -> nn.Module:
    match name:
        case "layernorm":
            return nn.LayerNorm(d_K , elementwise_affine=False)
        case "rmsnorm":
            return nn.RMSNorm(d_K , elementwise_affine=False)
        case _:
            raise ValueError(f"norm: {name} is an invalid norm name. Use `layernorm`, `rmsnorm`, or `sphericalnorm`")