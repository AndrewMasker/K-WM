# `kwm/models/kwm_det`

Deterministic Knowledge-State World Model (**K-WM-Det**): continuous knowledge tokens **K** updated by prediction model **P** and residual correction model **C** (with perception readout **R**), and grounded by observation decoder **D**. See [`docs/det_method_overview.md`](../../../docs/det_method_overview.md) for the method and variants.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `KWMDetConfig` and nested `PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, and `DecoderConfig` dataclasses (single source of truth for all implemented `kwm_det` settings, types, and defaults) |
| [norms.py](norms.py) | `K_NORMS`, `SphericalNorm`, and `make_K_norm`: idempotent, parameter-free per-token normalizations (`rmsnorm`, `layernorm`, `sphericalnorm`) applied after P and C |
| [blocks.py](blocks.py) | Shared pre-norm `MultiHeadAttention` (fused SDPA with optional `return_attn` explicit fallback), `TransformerMLP`, `TransformerBlock`, `Transformer` (with trailing LayerNorm), and `make_2d_sincos` |
| [embeddings.py](embeddings.py) | `PatchPositionEmbedding` (fixed 2D sin-cos grid + learned modality offset), `VisualEmbedding`, and `Vec2TokensEmbedding` (bias-free linear projections + per-token `mod_emb`) |
| [encoder.py](encoder.py) | `DinoV2Encoder`: frozen DINOv2 ViT-S/14 wrapper matching DINO-WM's 224 → 196 pre-encoder resize so both models share one 14×14 patch cache |
| [perception.py](perception.py) | `PerceptionReadout` (**R**): embeds visual patches and proprioception to `d_obs` and cross-attends from `[K̂, x_q_glob]` to return `(z_obs, z_glob, attn)` |
| [predictor.py](predictor.py) | `Predictor` (**P**): `Vec2TokensEmbedding` on chunked actions + joint self-attention over `[K, A]` + zero-initialized residual `out_proj` + idempotent `K_norm` |
| [corrector.py](corrector.py) | `Corrector` (**C**): `PerceptionReadout`, `pair_proj([K̂, z_obs])`, `z_glob + glob_emb`, self-attention `Transformer`, zero-initialized residual `out_proj`, and `K_norm`; returns `(K_next, delta_K, z)` |
| [decoder.py](decoder.py) | `Decoder` (**D**): shared cross-attention trunk (no self-attention among queries) decoding visual patches (with optional 1D/2D `patch_idx` subsampling) and proprioception (`proprio_emb`) into full `visual_dim` and `proprio_dim` outputs |
| [model.py](model.py) | `KWMDetBelief`, `KWMDet` (module assembly, `from_config`, `configure_perf`, `encode_obs`, belief-interface methods `init_belief`/`predict`/`correct`/`decode`, the closed- and open-loop training `loss`, and the training hooks `configure_optimizers`/`train_window`/`trainable_state_dict`), and `build` |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.kwm_det` package |

## Implementation status

- **Implemented and unit-tested (`tests/test_kwm_det.py`):** `config.py`, `norms.py`, `blocks.py`, `embeddings.py`, `encoder.py`, `perception.py`, `predictor.py`, `corrector.py`, `decoder.py`, and `KWMDet` construction / `from_config`.
- **Written, not yet unit-tested:** `model.py` belief methods and training contract (`loss`, `configure_optimizers`, `train_window`, `trainable_state_dict`).
- **In progress:** Hydra schema registration (`kwm/config/schema.py`, `configs/model/`) and planner integration.
