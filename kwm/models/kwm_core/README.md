# `kwm/models/kwm_core`

Shared filter and proprioception library for Knowledge-State World Models (**K-WM**): continuous knowledge tokens **K**, prediction model **P**, residual correction model **C** (with perception readout **R**), shared proprioception readout **D**\_prop (`ProprioReadout`), and the shared closed-/open-loop filter pass. See [`docs/method_overview.md`](../../../docs/method_overview.md).

This package is a library, not a runnable model — it deliberately does not export `build()`, so [`kwm/registry.py`](../../registry.py) rejects `model.name=kwm_core`. Runnable K-WM variants ([`kwm/models/kwm_patch/`](../kwm_patch/README.md), [`kwm/models/kwm_lp/`](../kwm_lp/README.md)) inherit from `KWMBase` and `KWMCoreConfig` and add only their visual grounding heads and losses.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `KWMCoreConfig`, `CoreLossConfig`, and nested `PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, and `ProprioReadoutConfig` dataclasses |
| [norms.py](norms.py) | `K_NORMS`, `SphericalNorm`, `make_K_norm`, and `K_noise_sigma`: idempotent, parameter-free per-token normalizations (`rmsnorm`, `layernorm`, `sphericalnorm`) and norm-aware Gaussian noise scaling |
| [blocks.py](blocks.py) | Shared pre-norm `MultiHeadAttention` (fused SDPA with optional `return_attn` explicit fallback), `TransformerMLP`, `TransformerBlock`, `Transformer` (with trailing LayerNorm), and `make_2d_sincos` |
| [embeddings.py](embeddings.py) | `PatchPositionEmbedding` (fixed 2D sin-cos grid + learned modality offset), `VisualEmbedding`, and `Vec2TokensEmbedding` (bias-free linear projections + per-token `mod_emb`) |
| [encoder.py](encoder.py) | `DinoV2Encoder`: frozen DINOv2 ViT-S/14 wrapper matching DINO-WM's 224 → 196 pre-encoder resize so all models share one 14×14 patch cache |
| [perception.py](perception.py) | `PerceptionReadout` (**R**): embeds visual patches and proprioception to `d_obs` and cross-attends from `[K̂, x_q_glob]` to return `(z_obs, z_glob, attn)` |
| [predictor.py](predictor.py) | `Predictor` (**P**): `Vec2TokensEmbedding` on chunked actions + joint self-attention over `[K, A]` + zero-initialized residual `out_proj` + optional train-time noise + idempotent `K_norm` |
| [corrector.py](corrector.py) | `Corrector` (**C**): `PerceptionReadout`, `pair_proj([K̂, z_obs])`, `z_glob + glob_emb`, self-attention `Transformer`, zero-initialized residual `out_proj`, optional train-time noise, and `K_norm`; returns `(K_next, delta_K, z)` |
| [proprio.py](proprio.py) | Shared proprioception readout head **D**\_prop (`ProprioReadout`): content-query cross-attention head on **K** returning `(B, d_proprio)` |
| [base.py](base.py) | `KWMBelief`, `FilterRollout`, and `KWMBase` (shared submodules including `proprio_readout`, `from_config`, `configure_perf`, `encode_obs`, `read_proprio`, belief-interface methods `init_belief`/`predict`/`correct`/`open_loop_rollout`, `_run_filter_losses`, and training hooks `configure_optimizers`/`train_window`/`trainable_state_dict`) |
| [`__init__.py`](__init__.py) | Public library exports for `kwm.models.kwm_core` (no `build`) |
