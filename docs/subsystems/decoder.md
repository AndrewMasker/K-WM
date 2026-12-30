# Grounding heads: shared `D_prop`, visual patch decoder `D_vis`, and Lp heads

This doc covers the heads that ground and read targets out of the unordered knowledge set **K**:

- **Shared proprioception readout D\_prop** (`ProprioReadout` in [`kwm/models/kwm_core/proprio.py`](../../kwm/models/kwm_core/proprio.py)): predicts the robot's measured state **o**\_prop (`L_prop`, `L_roll_prop`) directly on **K** across both `kwm_patch` and `kwm_lp`, and provides the `alpha`-weighted proprioception planning cost for both models.
- **Visual patch decoder D\_vis (`kwm_patch`)** (`Decoder` in [`kwm/models/kwm_patch/decoder.py`](../../kwm/models/kwm_patch/decoder.py)): predicts the frozen visual encoder patch tokens **O**\_vis (`L_rec_viz`, optional `L_pred_viz` and `L_init_rec_viz`, and `L_roll_rec_viz`), combined with shared **D**\_prop in `KWMPatch.decode`.
- **$L_p$ visual grounding E & H (`kwm_lp`)** (implemented in [`kwm/models/kwm_lp/`](../../kwm/models/kwm_lp/README.md), detailed in [lp_grounding.md](lp_grounding.md)): stateless RDMReg-regularized **visual-only** target encoder **E** (`TargetEncoder`) over **O**\_vis and content-query prediction head **H** (`ObsHead`) (`L_obs`, `L_roll_obs`, `L_rdmreg`), dropping **D**\_vis while sharing **D**\_prop from `kwm_core`.

## Shared proprioception readout D\_prop (`kwm_core`)

Implemented in [`kwm/models/kwm_core/proprio.py`](../../kwm/models/kwm_core/proprio.py) (configured by `ProprioReadoutConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)):

- Holds a single learned content query `(1, 1, d_prop)`, cross-attends into **K** via a pre-norm `Transformer` (`proprio_readout.depth` blocks + final LayerNorm), and projects via a linear head to `(B, d_proprio)`.
- Permutation-invariant over **K**.
- Owned by `KWMBase` (`self.proprio_readout`, `read_proprio`, `L_prop`, and `L_roll_prop` in `_run_filter_losses`) so both `kwm_patch` and `kwm_lp` ground agent proprioception identically on **K** and score proprioception identically during CEM planning (`alpha * MSE(D_prop(K), goal.proprio)`).

## Visual patch decoder D\_vis (`kwm_patch`)

For each target visual patch token, **D**\_vis builds a query from that patch's fixed 2D position and visual modality embedding, attends over the `n_K` knowledge tokens, and predicts the patch's target features. In `KWMPatch.decode(belief, patch_idx)`, **D**\_vis and shared **D**\_prop return `{"visual": D_vis(K, patch_idx), "proprio": D_prop(K)}`.

Implemented in `Decoder` ([`kwm/models/kwm_patch/decoder.py`](../../kwm/models/kwm_patch/decoder.py), configured by `DecoderConfig` in [`kwm/models/kwm_patch/config.py`](../../kwm/models/kwm_patch/config.py)):

| | Shape | Notes |
| --- | --- | --- |
| In: K | `n_K × d_K` | One-step prediction `K_hat_closed`, closed-loop state `K_closed`, or open-loop imagined state `K_open` |
| In: `patch_idx` (optional) | `None`, 1D `(M,)`, or 2D `(B, M)` | Indices into the 196 visual patches (14×14 for DINOv2 at 196×196); `None` decodes all patches |
| Out | `n_vis × d_viz` | Full frozen feature width (`visual_dim`, 384 for DINOv2 ViT-S/14); PCA width `p` (64–128) is a variant |

Visual queries come from **D**\_vis's own `PatchPositionEmbedding` (separate from **R**'s, at width `decoder.d_dec`). A pre-norm cross-attention `Transformer` (`decoder.depth` blocks into `x_kv = K` + final LayerNorm; `decoder.d_dec` may differ from `d_K`) runs with **no self-attention among queries**, so cost is linear in `n_vis` and subsampled decodes via `patch_idx` match full decodes identically. `visual_head` projects `(B, n_vis, d_dec) → (B, n_vis, d_viz)`.

### Visual target shaping (`kwm_patch`)

`Decoder.visual_head` predicts full `visual_dim` (384) features directly (no PCA layer), and `KWMPatch.visual_target` ([`model.py`](../../kwm/models/kwm_patch/model.py)) shapes real visual tokens before every comparison:

1. Take the cached raw visual patch tokens from **O**ₜ₊₁ (`obs["visual"]`).
2. Optionally apply parameter-free per-token LayerNorm (`decoder.viz_target_layernorm`, on by default so an untrained MSE starts near 1 per element).
3. **Variant:** project with a fixed per-dataset PCA basis (64–128 components fitted on the training split).
4. Stop-gradient (frozen encoder).

Loss is MSE per element. In training, `KWMPatch.decode_random_patches` decodes `loss.n_rec_patches` (M) distinct patches per state chosen uniformly at random (change-weighted sampling for half of the patches and 2×2 spatial pooling remain variants).

## Lp visual grounding E & H (`kwm_lp`)

Implemented in [`kwm/models/kwm_lp/`](../../kwm/models/kwm_lp/README.md) (configured by `TargetEncoderConfig`, `ObsHeadConfig`, and `RDMRegConfig` in [`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)). See [lp_grounding.md](lp_grounding.md) for the full intuition and derivation, and [../method_overview.md](../method_overview.md#variant-2-learned-target-lp-grounding-kwm_lp) for the summary:

- **Stateless visual-only target encoder E (`TargetEncoder`, `kwm/models/kwm_lp/target_encoder.py`):** embeds frozen visual patches **O**ₜ₊₁^vis with its own `VisualEmbedding` (never sees proprioception, **K**, or `a`), pools via `target_encoder.n_queries` learned queries cross-attending through a `Transformer` (no self-attention among queries), flattens and projects through a 2-layer MLP (`Linear -> LayerNorm -> GELU -> Linear`, no dropout in the projector) to `d_target`, and applies `RepReLU` when `rdmreg.rectify=True`. Regularized per timestep across the batch with **RDMReg** (unit-variance random-slice + axis-aligned exact-quantile 1D 2-Wasserstein matching).
- **Observation-embedding predictor head H (`ObsHead`, `kwm/models/kwm_lp/obs_head.py`):** holds `obs_head.n_queries` learned queries cross-attending into **K** through a pre-norm `Transformer` (permutation-invariant over **K**), flattens, applies a single `Linear` projection (no dropout) to `d_target`, and applies `RepReLU` when `rdmreg.rectify=True`. Supervised on `K_hat_closed` (`L_obs`) and `K_open` (`L_roll_obs`) via elementwise MSE `KWMLp.target_dist`.
- **Drops D\_vis, keeps shared D\_prop:** `KWMLp` subclasses `KWMBase` with no visual patch decoder **D**\_vis, pairing **E**(**O**\_vis) + **H** with `kwm_core`'s shared **D**\_prop.

## Other readout heads

| Head | Target | Trains K? |
| --- | --- | --- |
| **D**\_prop / `ProprioReadout` (`L_prop`, `L_roll_prop`) | Proprioceptive component of **O** (agent position and velocity on Push-T), shared in `kwm_core` | Yes (when `l_prop > 0`) |
| **H** / `ObsHead` (`L_obs`, `L_roll_obs`) | Jointly learned visual target **e** = **E**(**O**\_vis) in `kwm_lp` | Yes (through **K̂** and **K**_open) |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear/cross-attention heads, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

## Interface

```python
class ProprioReadout(nn.Module):          # kwm/models/kwm_core/proprio.py (shared proprio head D_prop)
    def forward(self, K: Tensor) -> Tensor:
        """Returns (B, d_proprio)."""

class Decoder(nn.Module):                 # kwm/models/kwm_patch/decoder.py (visual head D_vis)
    def forward(self, K: Tensor, patch_idx: Tensor | None = None) -> Tensor:
        """Returns (B, n_vis, d_viz)."""

# Combined decode in KWMPatch.decode(belief, patch_idx):
#   -> {"visual": D_vis(belief.K, patch_idx), "proprio": D_prop(belief.K)}

class TargetEncoder(nn.Module):           # kwm/models/kwm_lp/target_encoder.py (stateless visual-only E)
    def forward(self, visual: Tensor) -> Tensor:
        """Returns (B, d_target) from single-frame visual patches (B, n_patches, d_viz)."""

class ObsHead(nn.Module):                 # kwm/models/kwm_lp/obs_head.py (readout H)
    def forward(self, K: Tensor) -> Tensor:
        """Returns (B, d_target)."""
```

## Open questions

- Full `visual_dim` targets vs. fixed PCA (64 vs. 128), and whether 2×2 pooling is needed in **D**\_vis (`kwm_patch`).
- Proprioception ablations: testing `l_prop = l_roll_prop = 0` and `planner.alpha` sweeps across both `kwm_patch` and `kwm_lp`.
- Target geometry and capacity ablations for `kwm_lp` (`d_target`, `rdmreg.axis_weight`, `rdmreg.prior`, `rdmreg.rectify`, `rdmreg.mu`, `rdmreg.rep_relu_surrogate`, `loss.l_rdmreg`).
