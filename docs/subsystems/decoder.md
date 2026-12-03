# Grounding heads: observation decoder D, JEPA heads, and `ProprioReadout`

This doc covers the heads that read targets out of the unordered knowledge set **K**:

- **Shared `ProprioReadout`** (`kwm/models/kwm_core/proprio.py`): standalone content-query head predicting agent state, identical across visual grounding variants.
- **Vision-only observation decoder D** (`kwm/models/kwm_rec/decoder.py`): reconstructs frozen visual encoder patch tokens **O** (`L_rec_viz`, `L_roll_rec_viz`).
- **JEPA visual grounding E & H** (planned in `kwm/models/kwm_jepa/`): stateless RDMReg-regularized target encoder **E** and content-query prediction head **H** (`L_obs`, `L_roll_obs`, `L_rdmreg`), replacing **D**.

## Shared proprioception readout (`ProprioReadout`)

Implemented in [`kwm/models/kwm_core/proprio.py`](../../kwm/models/kwm_core/proprio.py) (configured by `ProprioReadoutConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)):

- Holds a single learned content query `(1, 1, d_prop)`, cross-attends into **K** via a pre-norm `Transformer` (`proprio_readout.depth` blocks + final LayerNorm), and projects via a linear head to `(B, d_proprio)`.
- Permutation-invariant over **K**.
- Kept inside `kwm_core` rather than inside `Decoder` so `kwm_rec` and `kwm_jepa` ground proprioception identically (or both disable it identically with `model.loss.l_prop=0 model.loss.l_roll_prop=0`), avoiding any proprio confound when comparing visual grounding losses.

## Vision-only observation decoder D (`kwm_rec`)

For each target visual patch token, **D** builds a query from that patch's fixed 2D position and visual modality embedding, attends over the `n_K` knowledge tokens, and predicts the patch's target features.

Implemented in `Decoder` ([`kwm/models/kwm_rec/decoder.py`](../../kwm/models/kwm_rec/decoder.py), configured by `DecoderConfig` in [`kwm/models/kwm_rec/config.py`](../../kwm/models/kwm_rec/config.py)):

| | Shape | Notes |
| --- | --- | --- |
| In: K | `n_K × d_K` | Closed-loop state `K_closed` or open-loop imagined state `K_open` |
| In: `patch_idx` (optional) | `None`, 1D `(M,)`, or 2D `(B, M)` | Indices into the 196 visual patches (14×14 for DINOv2 at 196×196); `None` decodes all patches |
| Out | `n_vis × d_viz` | Full frozen feature width (`visual_dim`, 384 for DINOv2 ViT-S/14); PCA width `p` (64–128) is a variant |

Visual queries come from **D**'s own `PatchPositionEmbedding` (separate from **R**'s, at width `decoder.d_dec`). A pre-norm cross-attention `Transformer` (`decoder.depth` blocks into `x_kv = K` + final LayerNorm; `decoder.d_dec` may differ from `d_K`) runs with **no self-attention among queries**, so cost is linear in `n_vis` and subsampled decodes via `patch_idx` match full decodes identically. `visual_head` projects `(B, n_vis, d_dec) → (B, n_vis, d_viz)`.

`KWMRec.decode(belief, patch_idx)` combines `self.decoder(belief.K, patch_idx)` and `self.proprio_readout(belief.K)` into `{"visual", "proprio"}`.

### Visual target shaping (`kwm_rec`)

`Decoder.visual_head` predicts full `visual_dim` (384) features directly (no PCA layer), and `KWMRec.visual_target` ([`model.py`](../../kwm/models/kwm_rec/model.py)) shapes real tokens before every comparison:

1. Take the cached raw patch tokens **O**ₜ₊₁.
2. Optionally apply parameter-free per-token LayerNorm (`decoder.viz_target_layernorm`, on by default so an untrained MSE starts near 1 per element).
3. **Variant:** project with a fixed per-dataset PCA basis (64–128 components fitted on the training split).
4. Stop-gradient (frozen encoder).

Loss is MSE per element. In training, `KWMRec.decode_random_patches` decodes `loss.n_rec_patches` (M) distinct patches per state chosen uniformly at random (change-weighted sampling for half of the patches and 2×2 spatial pooling remain variants).

## Planned JEPA visual grounding (`kwm_jepa`)

See [../method_overview.md](../method_overview.md#variant-2-jepa-grounding-kwm_jepa-planned-next):

- **Stateless target encoder E** (`O_{t+1} → e_{t+1}`): learned attention pooling over cached DINOv2 patches + MLP + `RepReLU`, regularized per timestep across the batch with **RDMReg** (sliced 2-Wasserstein matching to Rectified Laplace). Because **E** never sees **K** or `a`, **P** and **C** cannot cheat by ignoring observations.
- **Observation-embedding predictor head H** (`K → e_hat`): content-query cross-attention head over **K** (matching `ProprioReadout`'s pattern, ending with `RepReLU`), supervised on `K_hat_closed` (`L_obs`) and `K_open` (`L_roll_obs`).

## Other readout heads

| Head | Target | Trains K? |
| --- | --- | --- |
| `ProprioReadout` (`L_prop`, `L_roll_prop`) | Agent state (position and velocity on Push-T), shared in `kwm_core` | Yes (when `l_prop > 0`) |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear head, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

## Interface

```python
class ProprioReadout(nn.Module):          # kwm/models/kwm_core/proprio.py
    def forward(self, K: Tensor) -> Tensor:
        """Returns (B, d_proprio)."""

class Decoder(nn.Module):                 # kwm/models/kwm_rec/decoder.py (vision-only)
    def forward(self, K: Tensor, patch_idx: Tensor | None = None) -> Tensor:
        """Returns (B, n_vis, d_viz)."""
```

## Open questions

- Full `visual_dim` targets vs. fixed PCA (64 vs. 128), and whether 2×2 pooling is needed in `kwm_rec`.
- `ProprioReadout` on (`l_prop > 0`) vs. pure vision-only grounding (`l_prop = l_roll_prop = 0`) for both `kwm_rec` and `kwm_jepa`.
- Target width `d_target`, RDMReg exponent `p` (sparse Laplace vs. dense Gaussian), and `λ_RDMReg` for `kwm_jepa`.
