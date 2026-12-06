"""Correction model C for K-WM: K_{t+1} = C(K̂_{t+1} , O_{t+1}) (see docs/method_overview.md).

C updates P's predicted knowledge tokens K̂ with what the real observation O
that followed the executed action shows. Rather than rebuilding K from scratch,
C outputs a residual delta_K per knowledge token and normalizes K̂ + delta_K.

What happens in ``Corrector.forward``::

    (K_hat , obs)                  -> PerceptionReadout  -> z_obs (B , n_K , d_K), z_glob (B , n_glob , d_K)
    cat([K_hat , z_obs] , dim=-1)  -> pair_proj          -> K_tokens    (B , n_K , d_K)
    z_glob + glob_emb                                    -> glob_tokens (B , n_glob , d_K)
    cat([K_tokens , glob_tokens])  -> Transformer        -> x           (B , n_K + n_glob , d_K)
    split off the K tokens         -> zero-init out_proj -> delta_K     (B , n_K , d_K)
    residual + K norm                                    -> K           (B , n_K , d_K)

Key properties:
- **Permutation-equivariant over K.** Each knowledge token k̂^i is paired with
  its own perception token z_obs^i through one shared ``pair_proj`` (no index
  embedding). Only the global perception tokens carry per-slot learned
  embeddings (``glob_emb``). Each knowledge token is updated in place, so
  token i of K stays paired with token i of K̂.
- **Zero-initialized residual.** ``out_proj`` starts at exact zero (weights and
  bias), so before training ``delta_K = 0`` and ``K = norm(K̂)`` (C begins as
  the identity on P's prediction). On step 0, ``out_proj`` gets gradients from
  the state losses while ``perception_readout`` already gets gradients directly
  if ``L_var`` is applied to ``z["z_obs"]`` / ``z["z_glob"]``; from step 1
  onward, state-loss gradients flow through the entire corrector stack.
"""

from __future__ import annotations

import torch
from torch import nn

from .blocks import Transformer , mark_cudagraph_step
from .norms import K_noise_sigma , make_K_norm
from .perception import PerceptionReadout


class Corrector(nn.Module):
    """K-WM correction model C: (K̂_{t+1} , O_{t+1}) -> (K_{t+1} , delta_K , z).

    Args (keyword only, since several consecutive arguments are plain ints):
        d_obs: shared observation token width inside ``PerceptionReadout``.
        n_glob: number of learned global perception queries (>= 0).
        d_K: knowledge token width; also the readout and transformer width.
        n_heads_perception: attention heads in ``PerceptionReadout``; must divide ``d_K``.
        n_patches: visual tokens per frame, a square grid (``VisualEmbedding``).
        d_pos: width of the 2D sin-cos position code; must be divisible by 4.
        d_viz: frozen visual encoder feature width (384 for DINOv2 ViT-S/14).
        n_proprio: tokens the agent-state vector is split into (>= 1).
        d_proprio: agent-state vector width (4 on Push-T).
        depth: number of self-attention transformer blocks in the correction head (>= 1).
        n_heads_corrector: attention heads per block in the correction head; must divide ``d_K``.
        norm: idempotent token norm applied after the residual add
            (``"layernorm" | "rmsnorm" | "sphericalnorm"``, see norms.py).
        hidden_ratio: MLP expansion factor inside ``Transformer`` (default 4.0).
        dropout: MLP dropout rate inside ``Transformer`` (default 0.0).
        noise_scale: dimensionless train-time Gaussian noise scale added before
            ``K_norm`` (converted to per-coordinate std via ``sigma``; turns
            ``L_rep`` into an information price during training, 0 disables,
            and eval mode is always deterministic).

    Shapes:
        K:       (B , n_K , d_K)
        obs:     ``{"visual": (B , n_patches , d_viz) , "proprio": (B , d_proprio)}``
        Returns: ``(K_next (B , n_K , d_K) , delta_K (B , n_K , d_K) , z)``
    """

    def __init__(self , * , d_obs: int , n_glob: int , d_K: int , n_heads_perception: int ,
                 n_patches: int , d_pos: int , d_viz: int , n_proprio: int , d_proprio: int ,
                 depth: int , n_heads_corrector: int , norm: str ,
                 hidden_ratio: float = 4.0 , dropout: float = 0.0 , noise_scale: float = 0.0 ,
                 qk_norm: bool = True):
        """Build the perception readout, pair/global projections, transformer, zero-init head and K norm."""
        super().__init__()
        self.d_K = d_K                                                        # kept for deriving noise sigma from noise_scale and norm
        self.norm_name = norm                                                 # kept for deriving noise sigma from noise_scale and norm
        self.noise_scale = noise_scale                                        # train-time noise-to-signal ratio on normalized K_mean (0 disables)
        K_noise_sigma(noise_scale , norm , d_K)                               # validate noise_scale, norm and d_K eagerly at construction
        self.n_glob = n_glob                                                  # kept for splitting K back off after the transformer

        # Stage 1 (Look): K̂ queries the observation tokens -> z_obs paired with K̂, plus z_glob.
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
            norm      = norm ,
            qk_norm   = qk_norm ,
        )

        # Stage 2 (Correct): fuse each (k̂^i , z_obs^i) pair, append global tokens, and mix via self-attention.
        self.pair_proj = nn.Linear(2 * d_K , d_K)                             # [k̂^i | z_obs^i] -> one token of width d_K; bias acts as the K-pair type offset
        self.glob_emb = nn.Parameter(torch.randn(1 , n_glob , d_K) * 0.02)    # per-slot type/identity offset for z_glob (PerceptionReadout adds no residual from x_q_glob)
        self.transformer = Transformer(dim=d_K , depth=depth , n_heads=n_heads_corrector ,
                                       hidden_ratio=hidden_ratio , dropout=dropout , qk_norm=qk_norm)

        # Zero-initialized output head so delta_K = 0 at init (C starts as identity on K̂).
        self.out_proj = nn.Linear(d_K , d_K)                                  # (B , n_K , d_K) -> (B , n_K , d_K)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Stage 3 (Normalize): project K̂ + delta_K (+ optional train noise) back onto K's normalized manifold.
        self.norm = make_K_norm(name=norm , d_K=d_K)                          # idempotent per-token norm on K̂ + delta_K

    @property
    def sigma(self) -> float:
        """Per-coordinate Gaussian noise std derived from ``noise_scale``, ``norm_name`` and ``d_K``."""
        return K_noise_sigma(self.noise_scale , self.norm_name , self.d_K)

    def forward(self , K: torch.Tensor , obs: dict , return_attn: bool = False ,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor , torch.Tensor , dict[str , torch.Tensor | None]]:
        """Correct predicted knowledge tokens ``K`` using one frame's observation ``obs``.

        Args:
            K: P's predicted knowledge tokens K̂, (B , n_K , d_K).
            obs: single-frame observation dict ``{"visual": (B , n_patches , d_viz) , "proprio": (B , d_proprio)}``.
            return_attn: also return the perception readout's softmax weights for
                attention-entropy diagnostics (slower than fused SDPA).
            generator: optional ``torch.Generator`` for repeatable train-time
                Gaussian noise when ``sigma > 0``.

        Returns:
            K_next: (B , n_K , d_K), normalized corrected knowledge tokens (noisy in train mode when ``sigma > 0``).
            delta_K: (B , n_K , d_K), pre-norm residual correction (for noiseless mean losses and logging ``||Δ||``).
            z: ``{"z_obs": (B , n_K , d_K) , "z_glob": (B , n_glob , d_K) , "attn": ...}``
                for ``L_var`` on perception tokens and attention-entropy diagnostics.
        """
        if K.ndim != 3:                                                         # fail loudly on missing batch or token axis
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")

        z_obs , z_glob , attn = self.perception_readout(K , obs , return_attn)  # (B , n_K , d_K), (B , n_glob , d_K), weights or None

        K_tokens = self.pair_proj(torch.cat([K , z_obs] , dim=-1))              # (B , n_K , 2 * d_K) -> (B , n_K , d_K), paired in place
        glob_tokens = z_glob + self.glob_emb                                    # (B , n_glob , d_K): add global slot/type embeddings

        mark_cudagraph_step(self.transformer)                                   # safe under compile_mode="reduce-overhead" / "max-autotune"
        x = self.transformer(torch.cat([K_tokens , glob_tokens] , dim=1))       # (B , n_K + n_glob , d_K): cross-token mixing

        delta_K , _ = x.split([K.shape[1] , self.n_glob] , dim=1)               # keep the n_K knowledge rows, discard the n_glob global rows
        delta_K = self.out_proj(delta_K)                                        # (B , n_K , d_K): starts at 0 before training

        # Normalize BEFORE adding noise so radial inflation of delta_K cannot shrink effective sigma.
        K_mean = self.norm(K + delta_K)                                         # on-manifold noiseless corrected mean
        if self.training and self.sigma > 0:                                    # train-time noisy channel: turns L_rep into a true information price
            noise = torch.randn(K_mean.shape , device=K_mean.device , dtype=K_mean.dtype , generator=generator)
            K = self.norm(K_mean + self.sigma * noise)                          # re-project back onto K's normalized manifold
        else:
            K = K_mean

        z = {"z_obs": z_obs , "z_glob": z_glob , "attn": attn}                  # exposed for L_var(Z) and readout entropy diagnostics

        return K , delta_K , z
