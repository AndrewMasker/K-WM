import torch
import torch.nn.functional as F
from torch import nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self , d_x_q: int , d_x_kv: int , dim: int , n_heads: int):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim of {dim} must be divisible by the number of heads of {n_heads}")
        self.n_heads = n_heads
        self.d_head = dim // n_heads
        self.norm_x_q = nn.LayerNorm(normalized_shape=d_x_q)
        self.norm_x_kv = nn.LayerNorm(normalized_shape=d_x_kv)
        self.to_q = nn.Linear(in_features=d_x_q , out_features=dim , bias=False)
        self.to_kv = nn.Linear(in_features=d_x_kv , out_features=dim*2 , bias=False)
        self.to_out = nn.Linear(in_features=dim , out_features=d_x_q)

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

class TransformerMLP(nn.Module):
    def __init__(self , dim: int , hidden_ratio: float = 4.0 , dropout: float = 0.0):
        super().__init__()
        self.d_hidden = int(round(dim * hidden_ratio))
        self.norm = nn.LayerNorm(normalized_shape=dim)
        self.expand = nn.Linear(in_features=dim , out_features=self.d_hidden)
        self.contract = nn.Linear(in_features=self.d_hidden , out_features=dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self , x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.expand(self.norm(x)))
        x = self.dropout(x)
        return self.dropout(self.contract(x))

class TransformerBlock(nn.Module):
    def __init__(self , dim: int , n_heads: int , d_x_kv: int | None = None , hidden_ratio: float = 4.0 , dropout: float = 0.0):
        super().__init__()
        if d_x_kv is None:
            d_x_kv = dim
        self.attention = MultiHeadAttention(d_x_q=dim , d_x_kv=d_x_kv , dim=dim , n_heads=n_heads)
        self.mlp = TransformerMLP(dim=dim , hidden_ratio=hidden_ratio , dropout=dropout)

    def forward(self , x_q: torch.Tensor , x_kv: torch.Tensor | None = None) -> torch.Tensor:
        if x_kv is None:
            x_kv = x_q
        attention_out , _ = self.attention(x_q , x_kv)
        x_q = x_q + attention_out
        return x_q + self.mlp(x_q)

class Transformer(nn.Module):
    def __init__(self , dim: int , depth: int , n_heads: int , d_x_kv: int | None = None , hidden_ratio: float = 4.0 , dropout: float = 0.0):
        super().__init__()
        if d_x_kv is None:
            d_x_kv = dim
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=dim , n_heads=n_heads , d_x_kv=d_x_kv , hidden_ratio=hidden_ratio , dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(normalized_shape=dim)

    def forward(self , x_q: torch.Tensor , x_kv: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x_q = block(x_q , x_kv)
        return self.final_norm(x_q)

def make_2d_sincos(h: int , w: int , dim: int):
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4. Currently {dim}")
    x = torch.linspace(-1.0 , 1.0 , w)
    y = torch.linspace(-1.0 , 1.0 , h)
    gy , gx = torch.meshgrid(y , x , indexing="ij")
    gx = gx.reshape(-1 , 1) # row major
    gy = gy.reshape(-1 , 1) # row major

    freqs = math.pi * (2.0 ** (torch.linspace(0.0 , 3.0 , dim // 4)))

    x_emb = torch.cat([torch.sin(gx * freqs) , torch.cos(gx * freqs)] , dim=-1)
    y_emb = torch.cat([torch.sin(gy * freqs) , torch.cos(gy * freqs)] , dim=-1)

    return torch.cat([x_emb , y_emb] , dim=-1) # (h*w , dim)
