"""Prediction model P for K-WM: K̂_{t+1} = P(K_t , a_t) (see docs/method_overview.md).

P rolls the unordered set of knowledge tokens K forward one model step from a
chunked action vector a, with no observation. It is what the planner searches
over during open-loop rollouts, and its prediction K̂ is what the correction
model C subsequently updates when the real observation arrives.

What happens in ``Predictor.forward``::

    a (B , d_a)                -> Vec2TokensEmbedding -> A (B , n_A , d_K)
    [K , A]                    -> concat on dim=1     -> x (B , n_K + n_A , d_K)
    x                          -> Transformer         ->   (B , n_K + n_A , d_K)
    split off the K tokens                            ->   (B , n_K , d_K)
    zero-init out_proj                                -> delta_K (B , n_K , d_K)
    residual + K norm                                 -> K_hat   (B , n_K , d_K)

Key properties:
- **Permutation-equivariant over K.** Knowledge tokens receive no positional or
  per-token embedding; only the action tokens from ``Vec2TokensEmbedding``
  carry learned token embeddings (``mod_emb``). Each knowledge token is updated
  in place, so token i of K̂ stays paired with token i of K.
- **Zero-initialized residual.** ``out_proj`` starts at exact zero (weights and
  bias), so before training ``delta_K = 0`` and ``K_hat = norm(K)`` ("nothing
  changes" is the default). On the very first backward pass ``out_proj`` gets
  non-zero gradients while the transformer and action embedding get zero; once
  the optimizer steps ``out_proj`` away from zero, gradients flow through the
  whole stack.
"""

from __future__ import annotations

import torch
from torch import nn

from .blocks import Transformer , mark_cudagraph_step
from .embeddings import Vec2TokensEmbedding
from .norms import K_noise_sigma , make_K_norm


class Predictor(nn.Module):
    """K-WM dynamics model P: (K_t , a_t) -> K̂_{t+1}.

    Args (keyword only, since several consecutive arguments are plain ints):
        d_K: knowledge token width; also the transformer and action-token width.
        n_A: number of tokens the action vector is split into (>= 1).
        d_a: width of one model-step action vector (e.g. ``frameskip * action_dim``
            = 10 on Push-T).
        depth: number of self-attention transformer blocks (>= 1).
        n_heads: attention heads per block; must divide ``d_K``.
        norm: idempotent token norm applied after the residual add
            (``"layernorm" | "rmsnorm" | "sphericalnorm"``, see norms.py).
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` (default 0.0).
        noise_scale: dimensionless train-time Gaussian noise scale added before
            ``K_norm`` (converted to per-coordinate std via ``sigma``; 0 disables,
            and eval mode is always deterministic).

    Shapes:
        K:     (B , n_K , d_K)
        a:     (B , d_a)
        K_hat: (B , n_K , d_K)
    """

    def __init__(self , * , d_K: int , n_A: int , d_a: int , depth: int , n_heads: int ,
                 norm: str , hidden_ratio: float = 4.0 , dropout: float = 0.0 ,
                 noise_scale: float = 0.0 , qk_norm: bool = True):
        """Build the action embedding, transformer, zero-init projection and K norm (see the class docstring)."""
        super().__init__()
        self.d_K = d_K                                                                 # kept for deriving noise sigma from noise_scale and norm
        self.norm_name = norm                                                          # kept for deriving noise sigma from noise_scale and norm
        self.noise_scale = noise_scale                                                 # train-time noise-to-signal ratio on normalized K_mean (0 disables)
        K_noise_sigma(noise_scale , norm , d_K)                                        # validate noise_scale, norm and d_K eagerly at construction
        self.n_A = n_A                                                                 # kept for splitting K back off after the transformer

        self.action_emb = Vec2TokensEmbedding(d_token=d_K , n_tokens=n_A , d_vec=d_a)  # (B , d_a) -> (B , n_A , d_K)
        self.transformer = Transformer(dim=d_K , depth=depth , n_heads=n_heads ,       # self-attention over [K , A]
                                       hidden_ratio=hidden_ratio , dropout=dropout , qk_norm=qk_norm)

        # Zero-initialized output head so delta_K = 0 at init ("nothing changes" by default).
        self.out_proj = nn.Linear(d_K , d_K)                                           # (B , n_K , d_K) -> (B , n_K , d_K)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.norm = make_K_norm(name=norm , d_K=d_K)                                   # idempotent per-token norm on K + delta_K

    @property
    def sigma(self) -> float:
        """Per-coordinate Gaussian noise std derived from ``noise_scale``, ``norm_name`` and ``d_K``."""
        return K_noise_sigma(self.noise_scale , self.norm_name , self.d_K)

    def forward(self , K: torch.Tensor , a: torch.Tensor ,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """Roll knowledge tokens ``K`` forward one step under action ``a``: (B , n_K , d_K) , (B , d_a) -> (B , n_K , d_K)."""
        if K.ndim != 3:                                              # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        A = self.action_emb(a)                                       # (B , d_a) -> (B , n_A , d_K); also checks a.ndim == 2
        x = torch.cat([K , A] , dim=1)                               # (B , n_K + n_A , d_K): joint set of K and action tokens
        mark_cudagraph_step(self.transformer)                        # safe under compile_mode="reduce-overhead" / "max-autotune"
        x = self.transformer(x)                                      # (B , n_K + n_A , d_K): every token attends to every other
        delta_K , _ = x.split([K.shape[1] , self.n_A] , dim=1)       # keep the n_K knowledge rows, discard the n_A action rows
        delta_K = self.out_proj(delta_K)                             # (B , n_K , d_K): starts at 0 before training
        # Normalize BEFORE adding noise so radial inflation of delta_K cannot shrink effective sigma.
        K_mean = self.norm(K + delta_K)                              # on-manifold noiseless prediction
        if self.training and self.sigma > 0:                         # train-time noisy channel on normalized K_mean
            noise = torch.randn(K_mean.shape , device=K_mean.device , dtype=K_mean.dtype , generator=generator)
            return self.norm(K_mean + self.sigma * noise)            # re-project back onto K's normalized manifold
        return K_mean
