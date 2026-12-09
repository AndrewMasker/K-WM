# Grounding heads: multimodal observation decoder D (`D_vis`, `D_prop`) and Lp heads

This doc covers the heads that read targets out of the unordered knowledge set **K**:

- **Multimodal observation decoder D (`kwm_patch`)**: mirrors **R** by decoding **all modalities** of **O** from **K** through per-modality sub-heads (exposed together via `KWMPatch.decode`):
  - **Visual patch head D\_vis** (`Decoder` in `kwm/models/kwm_patch/decoder.py`): predicts the frozen visual encoder patch tokens **O**\_vis (`L_rec_viz`, `L_roll_rec_viz`).
  - **Proprioception head D\_prop** (`ProprioReadout`, currently in `kwm/models/kwm_core/proprio.py`): predicts the robot's measured state **o**\_prop (`L_prop`, `L_roll_prop`). Enabled in `kwm_patch` as part of **D** and disabled by default in `kwm_lp` (`l_prop = l_roll_prop = 0`).
- **$L_p$ observation grounding E & H** (planned in `kwm/models/kwm_lp/`, detailed in [lp_grounding.md](lp_grounding.md)): stateless RDMReg-regularized multimodal target encoder **E** over all modalities of **O** and content-query prediction head **H** (`L_obs`, `L_roll_obs`, `L_rdmreg`), replacing the entire multimodal decoder **D** (both **D**\_vis and **D**\_prop).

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

Implemented in [`kwm/models/kwm_core/proprio.py`](../../kwm/models/kwm_core/proprio.py) (configured by `ProprioReadoutConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)):

- Holds a single learned content query `(1, 1, d_prop)`, cross-attends into **K** via a pre-norm `Transformer` (`proprio_readout.depth` blocks + final LayerNorm), and projects via a linear head to `(B, d_proprio)`.
- Permutation-invariant over **K**.
- Serves as the proprioceptive sub-head **D**\_prop of the multimodal observation decoder **D**. It currently lives in `kwm_core` (gated by `l_prop` and `l_roll_prop`) and is disabled by default in `kwm_lp` (`l_prop = l_roll_prop = 0`, with a clean option to move it under `kwm_patch` alongside `Decoder` when `kwm_lp` is implemented).

## Planned Lp observation grounding (`kwm_lp`)

See [lp_grounding.md](lp_grounding.md) for the full intuition and derivation, and [../method_overview.md](../method_overview.md#variant-2-learned-target-lp-grounding-kwm_lp-planned-next) for the summary:

- **Stateless multimodal target encoder E** (`O_{t+1} → e_{t+1}`): embeds all modalities of **O**ₜ₊₁ (cached DINOv2 visual patches and normalized proprioception tokens on Push-T), pools via learned attention + MLP + `RepReLU`, and is regularized per timestep across the batch with **RDMReg** (sliced 2-Wasserstein matching to Rectified Laplace). Because **E** never sees **K** or `a`, **P** and **C** cannot cheat by ignoring observations.
- **Observation-embedding predictor head H** (`K → e_hat`): content-query cross-attention head over **K** (matching **D**\_prop's pattern, ending with `RepReLU`), supervised on `K_hat_closed` (`L_obs`) and `K_open` (`L_roll_obs`).
- **Drops all of D:** `kwm_lp` replaces the entire multimodal decoder **D** (both **D**\_vis and **D**\_prop, setting `l_prop = l_roll_prop = 0`), relying on **E**(**O**) + RDMReg to ground every modality.

## Other readout heads

| Head | Target | Trains K? |
| --- | --- | --- |
| **D**\_prop / `ProprioReadout` (`L_prop`, `L_roll_prop`) | Proprioceptive component of **O** (agent position and velocity on Push-T), part of **D** in `kwm_patch` (disabled by default in `kwm_lp`) | Yes (when `l_prop > 0`) |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear/cross-attention heads, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

## Interface

```python
class Decoder(nn.Module):                 # kwm/models/kwm_patch/decoder.py (visual head D_vis)
    def forward(self, K: Tensor, patch_idx: Tensor | None = None) -> Tensor:
        """Returns (B, n_vis, d_viz)."""

class ProprioReadout(nn.Module):          # kwm/models/kwm_core/proprio.py (proprio head D_prop)
    def forward(self, K: Tensor) -> Tensor:
        """Returns (B, d_proprio)."""

# Combined multimodal decoder D in KWMPatch.decode(belief, patch_idx):
#   -> {"visual": D_vis(belief.K, patch_idx), "proprio": D_prop(belief.K)}
```

## Open questions

- Full `visual_dim` targets vs. fixed PCA (64 vs. 128), and whether 2×2 pooling is needed in **D**\_vis (`kwm_patch`).
- Proprioception ablations: `kwm_patch` with `l_prop = l_roll_prop = 0` (visual-only **D**\_vis), and whether an auxiliary **D**\_prop head helps `kwm_lp` over multimodal **E**(**O**) alone.
- Target width `d_target`, RDMReg exponent `p` (sparse Rectified Laplace vs. dense Gaussian), and `λ_RDMReg` for `kwm_lp`.
