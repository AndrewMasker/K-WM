import torch
import torch.nn.functional as F
from torch import nn

class MultiHeadAttentionBlock(nn.Module):
    def __init__(self , d_x_q: int , d_x_kv: int , dim: int , n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = dim // n_heads
        self.norm_x_q = nn.LayerNorm(d_x_q)
        self.norm_x_kv = nn.LayerNorm(d_x_kv)
        self.to_q = nn.Linear(d_x_q , dim , bias=False)
        self.to_kv = nn.Linear(d_x_kv , dim*2 , bias=False)
        self.to_out = nn.Linear(dim , d_x_q)

    def forward(self , x_q: torch.Tensor , x_kv: torch.Tensor | None = None , return_attn: bool = False):
        if x_kv is None: # Self attention case
            x_kv = x_q
        B , n_q , _ = x_q.shape                          # Get batch dimension size and the number of query tokens
        n_kv = x_kv.shape[1]                             # Get number of key/value tokens

        # Get q with batch dimensions leading
        q = self.to_q(self.norm_x_q(x_q)).reshape(B , n_q , self.n_heads , self.d_head).transpose(1, 2)

        # Get k and v with batch dimensions leading
        k , v = self.to_kv(self.norm_x_kv(x_kv)).chunk(2 , dim=-1)
        k = k.reshape(B , n_kv , self.n_heads , self.d_head).transpose(1 , 2)
        v = v.reshape(B , n_kv , self.n_heads , self.d_head).transpose(1 , 2)

        if return_attn:                                  # Manually compute attention for entropy diagnostics
            attn = (q @ k.transpose(-2 , -1) * (self.d_head ** -.5)).softmax(dim=-1)
            out = attn @ v
        else:                                            # Use nice attention
            attn = None
            out = F.scaled_dot_product_attention(q , k , v)

        out = out.transpose(1 , 2).reshape(B , n_q , -1) # Reshape out of having head dimensions
        return self.to_out(out) , attn                   # Map out back to the dimension of the query tokens
