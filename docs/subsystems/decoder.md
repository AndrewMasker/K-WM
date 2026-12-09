# Grounding heads: observation decoder D, `ProprioReadout`, and Lp heads

This doc covers the heads that read targets out of the unordered knowledge set **K**:

- **Proprioception readout (`ProprioReadout`)** (currently in `kwm/models/kwm_core/proprio.py`): content-query head predicting agent state (`L_prop`, `L_roll_prop`). Conceptually part of `kwm_patch`'s observation-reconstruction grounding and disabled by default in `kwm_lp` (`l_prop = l_roll_prop = 0`).
- **Vision-only observation decoder D** (`kwm/models/kwm_patch/decoder.py`): predicts frozen visual encoder patch tokens **O** (`L_rec_viz`, `L_roll_rec_viz`).
- **$L_p$ observation grounding E & H** (planned in `kwm/models/kwm_lp/`, detailed in [lp_grounding.md](lp_grounding.md)): stateless RDMReg-regularized multimodal target encoder **E** over **O** (visual patches + proprioception) and content-query prediction head **H** (`L_obs`, `L_roll_obs`, `L_rdmreg`), replacing both **D** and `ProprioReadout`.

## Proprioception readout (`ProprioReadout`, used by `kwm_patch`)

Implemented in [`kwm/models/kwm_core/proprio.py`](../../kwm/models/kwm_core/proprio.py) (configured by `ProprioReadoutConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)):

- Holds a single learned content query `(1, 1, d_prop)`, cross-attends into **K** via a pre-norm `Transformer` (`proprio_readout.depth` blocks + final LayerNorm), and projects via a linear head to `(B, d_proprio)`.
- Permutation-invariant over **K**.
- Conceptually paired with **D** as `kwm_patch`'s observation-reconstruction grounding (reconstructing both visual patches and proprioception from **K**). It currently lives in `kwm_core` (gated by `l_prop` and `l_roll_prop`) and is disabled by default in `kwm_lp` (`l_prop = l_roll_prop = 0`, with a clean option to move it into `kwm_patch` when `kwm_lp` is implemented).

## Vision-only observation decoder D (`kwm_patch`)

For each target visual patch token, **D** builds a query from that patch's fixed 2D position and visual modality embedding, attends over the `n_K` knowledge tokens, and predicts the patch's target features.

Implemented in `Decoder` ([`kwm/models/kwm_patch/decoder.py`](../../kwm/models/kwm_patch/decoder.py), configured by `DecoderConfig` in [`kwm/models/kwm_patch/config.py`](../../kwm/models/kwm_patch/config.py)):

| | Shape | Notes |
| --- | --- | --- |
| In: K | `n_K × d_K` | Closed-loop state `K_closed` or open-loop imagined state `K_open` |
| In: `patch_idx` (optional) | `None`, 1D `(M,)`, or 2D `(B, M)` | Indices into the 196 visual patches (14×14 for DINOv2 at 196×196); `None` decodes all patches |
| Out | `n_vis × d_viz` | Full frozen feature width (`visual_dim`, 384 for DINOv2 ViT-S/14); PCA width `p` (64–128) is a variant |

Visual queries come from **D**'s own `PatchPositionEmbedding` (separate from **R**'s, at width `decoder.d_dec`). A pre-norm cross-attention `Transformer` (`decoder.depth` blocks into `x_kv = K` + final LayerNorm; `decoder.d_dec` may differ from `d_K`) runs with **no self-attention among queries**, so cost is linear in `n_vis` and subsampled decodes via `patch_idx` match full decodes identically. `visual_head` projects `(B, n_vis, d_dec) → (B, n_vis, d_viz)`.

`KWMPatch.decode(belief, patch_idx)` combines `self.decoder(belief.K, patch_idx)` and `self.proprio_readout(belief.K)` into `{"visual", "proprio"}`.

### Visual target shaping (`kwm_patch`)

`Decoder.visual_head` predicts full `visual_dim` (384) features directly (no PCA layer), and `KWMPatch.visual_target` ([`model.py`](../../kwm/models/kwm_patch/model.py)) shapes real tokens before every comparison:

1. Take the cached raw patch tokens **O**ₜ₊₁.
2. Optionally apply parameter-free per-token LayerNorm (`decoder.viz_target_layernorm`, on by default so an untrained MSE starts near 1 per element).
3. **Variant:** project with a fixed per-dataset PCA basis (64–128 components fitted on the training split).
4. Stop-gradient (frozen encoder).

Loss is MSE per element. In training, `KWMPatch.decode_random_patches` decodes `loss.n_rec_patches` (M) distinct patches per state chosen uniformly at random (change-weighted sampling for half of the patches and 2×2 spatial pooling remain variants).

## Planned Lp observation grounding (`kwm_lp`)

See [lp_grounding.md](lp_grounding.md) for the full intuition and derivation, and [../method_overview.md](../method_overview.md#variant-2-learned-target-lp-grounding-kwm_lp-planned-next) for the summary:

- **Stateless multimodal target encoder E** (`O_{t+1} → e_{t+1}`): embeds both cached DINOv2 visual patches and normalized proprioception tokens (the full observation **O**ₜ₊₁), pools via learned attention + MLP + `RepReLU`, and is regularized per timestep across the batch with **RDMReg** (sliced 2-Wasserstein matching to Rectified Laplace). Because **E** never sees **K** or `a`, **P** and **C** cannot cheat by ignoring observations.
- **Observation-embedding predictor head H** (`K → e_hat`): content-query cross-attention head over **K** (matching `ProprioReadout`'s pattern, ending with `RepReLU`), supervised on `K_hat_closed` (`L_obs`) and `K_open` (`L_roll_obs`).
- **No `ProprioReadout` loss:** `kwm_lp` runs with `l_prop = l_roll_prop = 0` (no explicit proprioception reconstruction in training or planning), relying on **E**(**O**) + RDMReg to ground both modalities.

## Other readout heads

| Head | Target | Trains K? |
| --- | --- | --- |
| `ProprioReadout` (`L_prop`, `L_roll_prop`) | Agent state (position and velocity on Push-T), used in `kwm_patch` grounding (disabled by default in `kwm_lp`) | Yes (when `l_prop > 0`) |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear/cross-attention heads, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

## Interface

```python
class ProprioReadout(nn.Module):          # kwm/models/kwm_core/proprio.py
    def forward(self, K: Tensor) -> Tensor:
        """Returns (B, d_proprio)."""

class Decoder(nn.Module):                 # kwm/models/kwm_patch/decoder.py (vision-only)
    def forward(self, K: Tensor, patch_idx: Tensor | None = None) -> Tensor:
        """Returns (B, n_vis, d_viz)."""
```

## Open questions

- Full `visual_dim` targets vs. fixed PCA (64 vs. 128), and whether 2×2 pooling is needed in `kwm_patch`.
- Proprioception ablations: `kwm_patch` with `l_prop = l_roll_prop = 0` (vision-only reconstruction), and whether an auxiliary `ProprioReadout` head helps `kwm_lp` over multimodal **E**(**O**) alone.
- Target width `d_target`, RDMReg exponent `p` (sparse Rectified Laplace vs. dense Gaussian), and `λ_RDMReg` for `kwm_lp`.
