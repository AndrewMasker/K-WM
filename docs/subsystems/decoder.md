# Grounding heads: multimodal observation decoder D (`D_vis`, `D_prop`) and Lp heads

This doc covers the heads that read targets out of the unordered knowledge set **K**:

- **Multimodal observation decoder D (`kwm_patch`)**: mirrors **R** by decoding **all modalities** of **O** from **K** through per-modality sub-heads (exposed together via `KWMPatch.decode`):
  - **Visual patch head D\_vis** (`Decoder` in `kwm/models/kwm_patch/decoder.py`): predicts the frozen visual encoder patch tokens **O**\_vis (`L_rec_viz`, `L_roll_rec_viz`).
  - **Proprioception head D\_prop** (`ProprioReadout` in `kwm/models/kwm_patch/proprio.py`): predicts the robot's measured state **o**\_prop (`L_prop`, `L_roll_prop`).
- **$L_p$ observation grounding E & H** (implemented in [`kwm/models/kwm_lp/`](../../kwm/models/kwm_lp/README.md), detailed in [lp_grounding.md](lp_grounding.md)): stateless RDMReg-regularized multimodal target encoder **E** (`TargetEncoder`) over all modalities of **O** and content-query prediction head **H** (`ObsHead`) (`L_obs`, `L_roll_obs`, `L_rdmreg`), with no observation decoder **D** (neither **D**\_vis nor **D**\_prop).

## Multimodal observation decoder D (`kwm_patch`)

Conceptually, **D**(**K**) decodes every modality in **O** from **K**—just as **R**(**K̂**, **O**) reads every modality in **O** into **C**. In `KWMPatch.decode(belief, patch_idx)`, **D** returns `{"visual": D_vis(K, patch_idx), "proprio": D_prop(K)}` so downstream planning and diagnostics interact with one multimodal decoder interface.

### Visual patch head D\_vis (`Decoder`)

For each target visual patch token, **D**\_vis builds a query from that patch's fixed 2D position and visual modality embedding, attends over the `n_K` knowledge tokens, and predicts the patch's target features.

Implemented in `Decoder` ([`kwm/models/kwm_patch/decoder.py`](../../kwm/models/kwm_patch/decoder.py), configured by `DecoderConfig` in [`kwm/models/kwm_patch/config.py`](../../kwm/models/kwm_patch/config.py)):

| | Shape | Notes |
| --- | --- | --- |
| In: K | `n_K × d_K` | Closed-loop state `K_closed` or open-loop imagined state `K_open` |
| In: `patch_idx` (optional) | `None`, 1D `(M,)`, or 2D `(B, M)` | Indices into the 196 visual patches (14×14 for DINOv2 at 196×196); `None` decodes all patches |
| Out | `n_vis × d_viz` | Full frozen feature width (`visual_dim`, 384 for DINOv2 ViT-S/14); PCA width `p` (64–128) is a variant |

Visual queries come from **D**\_vis's own `PatchPositionEmbedding` (separate from **R**'s, at width `decoder.d_dec`). A pre-norm cross-attention `Transformer` (`decoder.depth` blocks into `x_kv = K` + final LayerNorm; `decoder.d_dec` may differ from `d_K`) runs with **no self-attention among queries**, so cost is linear in `n_vis` and subsampled decodes via `patch_idx` match full decodes identically. `visual_head` projects `(B, n_vis, d_dec) → (B, n_vis, d_viz)`.

#### Visual target shaping (`kwm_patch`)

`Decoder.visual_head` predicts full `visual_dim` (384) features directly (no PCA layer), and `KWMPatch.visual_target` ([`model.py`](../../kwm/models/kwm_patch/model.py)) shapes real visual tokens before every comparison:

1. Take the cached raw visual patch tokens from **O**ₜ₊₁ (`obs["visual"]`).
2. Optionally apply parameter-free per-token LayerNorm (`decoder.viz_target_layernorm`, on by default so an untrained MSE starts near 1 per element).
3. **Variant:** project with a fixed per-dataset PCA basis (64–128 components fitted on the training split).
4. Stop-gradient (frozen encoder).

Loss is MSE per element. In training, `KWMPatch.decode_random_patches` decodes `loss.n_rec_patches` (M) distinct patches per state chosen uniformly at random (change-weighted sampling for half of the patches and 2×2 spatial pooling remain variants).

### Proprioception head D\_prop (`ProprioReadout`)

Implemented in [`kwm/models/kwm_patch/proprio.py`](../../kwm/models/kwm_patch/proprio.py) (configured by `ProprioReadoutConfig` in [`kwm/models/kwm_patch/config.py`](../../kwm/models/kwm_patch/config.py)):

- Holds a single learned content query `(1, 1, d_prop)`, cross-attends into **K** via a pre-norm `Transformer` (`proprio_readout.depth` blocks + final LayerNorm), and projects via a linear head to `(B, d_proprio)`.
- Permutation-invariant over **K**.
- Serves as the proprioceptive sub-head **D**\_prop of `kwm_patch`'s multimodal observation decoder **D** (`L_prop` and `L_roll_prop` in `KWMPatch.loss`), keeping `kwm_core` free of observation-decoding heads.

## Lp observation grounding E & H (`kwm_lp`)

Implemented in [`kwm/models/kwm_lp/`](../../kwm/models/kwm_lp/README.md) (configured by `TargetEncoderConfig`, `ObsHeadConfig`, and `RDMRegConfig` in [`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)). See [lp_grounding.md](lp_grounding.md) for the full intuition and derivation, and [../method_overview.md](../method_overview.md#variant-2-learned-target-lp-grounding-kwm_lp) for the summary:

- **Stateless multimodal target encoder E (`TargetEncoder`, `kwm/models/kwm_lp/target_encoder.py`):** embeds all modalities of **O**ₜ₊₁ with its own `VisualEmbedding` + `Vec2TokensEmbedding`, pools via `target_encoder.n_queries` learned queries cross-attending through a `Transformer` (no self-attention among queries), flattens and projects through a 2-layer MLP (`Linear -> LayerNorm -> GELU -> Linear`, no dropout in the projector) to `d_target`, and applies `RepReLU` when `rdmreg.rectify=True`. Regularized per timestep across the batch with **RDMReg** (unit-variance sliced 2-Wasserstein matching). Because **E** never sees **K** or `a`, **P** and **C** cannot cheat by ignoring observations.
- **Observation-embedding predictor head H (`ObsHead`, `kwm/models/kwm_lp/obs_head.py`):** holds `obs_head.n_queries` learned queries cross-attending into **K** through a pre-norm `Transformer` (permutation-invariant over **K**), flattens, applies a single `Linear` projection (no dropout) to `d_target`, and applies `RepReLU` when `rdmreg.rectify=True`. Supervised on `K_hat_closed` (`L_obs`) and `K_open` (`L_roll_obs`) via elementwise MSE `KWMLp.target_dist`.
- **Drops all of D:** `KWMLp` subclasses `KWMBase` with no observation decoder **D** (neither **D**\_vis nor **D**\_prop), relying on **E**(**O**) + RDMReg to ground every modality.

## Other readout heads

| Head | Target | Trains K? |
| --- | --- | --- |
| **D**\_prop / `ProprioReadout` (`L_prop`, `L_roll_prop`) | Proprioceptive component of **O** (agent position and velocity on Push-T), part of **D** in `kwm_patch` | Yes (when `l_prop > 0`) |
| **H** / `ObsHead` (`L_obs`, `L_roll_obs`) | Jointly learned multimodal target **e** = **E**(**O**) in `kwm_lp` | Yes (through **K̂** and **K**_open) |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear/cross-attention heads, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

## Interface

```python
class Decoder(nn.Module):                 # kwm/models/kwm_patch/decoder.py (visual head D_vis)
    def forward(self, K: Tensor, patch_idx: Tensor | None = None) -> Tensor:
        """Returns (B, n_vis, d_viz)."""

class ProprioReadout(nn.Module):          # kwm/models/kwm_patch/proprio.py (proprio head D_prop)
    def forward(self, K: Tensor) -> Tensor:
        """Returns (B, d_proprio)."""

# Combined multimodal decoder D in KWMPatch.decode(belief, patch_idx):
#   -> {"visual": D_vis(belief.K, patch_idx), "proprio": D_prop(belief.K)}

class TargetEncoder(nn.Module):           # kwm/models/kwm_lp/target_encoder.py (stateless E)
    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        """Returns (B, d_target) (supports arbitrary leading batch/time dims)."""

class ObsHead(nn.Module):                 # kwm/models/kwm_lp/obs_head.py (readout H)
    def forward(self, K: Tensor) -> Tensor:
        """Returns (..., d_target)."""
```

## Open questions

- Full `visual_dim` targets vs. fixed PCA (64 vs. 128), and whether 2×2 pooling is needed in **D**\_vis (`kwm_patch`).
- Proprioception ablations: `kwm_patch` with `l_prop = l_roll_prop = 0` (visual-only **D**\_vis), and whether an auxiliary **D**\_prop head helps `kwm_lp` over multimodal **E**(**O**) alone.
- Target geometry and capacity ablations for `kwm_lp` (`d_target`, `rdmreg.prior`, `rdmreg.rectify`, `rdmreg.mu`, `rdmreg.rep_relu_surrogate`, `loss.l_rdmreg`).
