# Perception: frozen encoders and the readout R

Two kinds of tokens are kept strictly apart. Observation tokens O are frozen encoder outputs and are the grounding target. Perception tokens Z are learned, are read out of O by queries from P's prediction, and are only ever an input to C.

## Frozen encoders

| Encoder | Tokens per frame | Use |
| --- | --- | --- |
| DINOv2 ViT-S/14 | 196 × 384 at 196×196 | First test. Same encoder and 224→196 resize DINO-WM plans Push-T with, so both models share one feature cache (see [dino_wm_baseline.md](dino_wm_baseline.md)) |
| V-JEPA 2 ViT-g | 256 × 1408 at 256×256 | Once motion matters. Check how V-JEPA 2-AC feeds it single frames |
| I-JEPA ViT-H/14 | 256 × 1280 at 224×224 | Image-only alternative |

**Which output.** Use the final-layer patch tokens, without the CLS token, as DINO-WM does. Keep the choice in config so a different layer can be tried.

### Feature cache

Because the encoders are frozen, O is computed once per dataset and stored.

| Item | Value |
| --- | --- |
| Stored | Raw patch tokens per frame, FP16, about 150 KB per frame for DINOv2 ViT-S (196 × 384) |
| Also stored | Per-dataset PCA basis (top 64–128 components) and its mean, fitted once on the training split |
| Keyed by | Dataset, episode, frame index, encoder name and version, image preprocessing |
| Not stored | LayerNorm'd or PCA'd targets. Derive them on load so the PCA size can change without re-encoding |

Fit the PCA on the training split only, so validation targets are not leaked into the basis.

## Perception readout R

$$
(\mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}) = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1})
$$

Implemented for deterministic K-WM in `PerceptionReadout` ([`kwm/models/kwm_det/perception.py`](../../kwm/models/kwm_det/perception.py)) and [`kwm/models/kwm_det/embeddings.py`](../../kwm/models/kwm_det/embeddings.py), with settings in `PerceptionConfig` ([`kwm/models/kwm_det/config.py`](../../kwm/models/kwm_det/config.py)):

1. Embed each available observation modality to the shared key/value width `perception.d_obs`:
   - **Visual (`VisualEmbedding`):** a bias-free linear projection of the raw patch features (`visual_dim → d_obs`) plus `PatchPositionEmbedding` (a fixed row-major 2D sin-cos grid on `[-1, 1]` with log-spaced frequencies from π/2 to 4π across `d_pos // 4` bands per axis, projected `d_pos → d_obs` without bias, plus one learned visual modality embedding `mod_emb`).
   - **Proprioception (`Vec2TokensEmbedding`):** one bias-free stacked linear layer splitting the normalized agent-state vector into `perception.n_proprio` tokens of width `d_obs`, each with its own learned `mod_emb`.
   - Concatenate both modalities along the token axis into `(B, n_patches + n_proprio, d_obs)`.
2. Form the queries by concatenating K̂ₜ₊₁ (`n_K` predicted knowledge tokens of width `d_K`, so each token looks where P expects its content to be) with `perception.n_glob` learned global queries `x_q_glob` (independent of any knowledge token, so R can pick up parts of the observation that no single knowledge token asked for).
3. One pre-norm multi-head cross-attention layer (`MultiHeadAttention`, `d_x_q = d_K`, `d_x_kv = d_obs`, inner width `d_K`, `perception.n_heads` heads; fused SDPA by default, explicit softmax when `return_attn=True`). No self-attention among queries and no residual from K̂, so each perception token depends only on its own query and the observation.
4. Split into `z_obs` (`n_K` tokens, paired one-to-one with K̂) and `z_glob` (`n_glob` global perception tokens). Deterministic C's head mixes paired `[k̂ⁱ ‖ z_obsⁱ]` with `z_glob + glob_emb` (see [det_method_overview.md](../det_method_overview.md)); stochastic C's head lets each sample slot attend over these pairs (see [correction_model.md](correction_model.md)).

R uses the raw (not PCA'd) encoder features as keys and values. Any PCA belongs to the target side only.

**Variants / potential changes:** visual-only observation tokens in R (leaving proprioception solely as a decoder target L_prop), setting `perception.n_glob = 0` (already supported; recovers the pure per-knowledge-token readout), or adding position/modality embeddings before a single shared projection instead of projecting features and position separately into `d_obs`.

## Losses that touch R

- **L_var on Z**: per-dimension standard deviation of `z_obs` (and `z_glob` when `n_glob > 0`) across the batch, per token, kept above a threshold.
- Everything else reaches R only through C.

R is never a training target. No loss compares Z with anything learned.

## Collapse signals specific to R

- Attention entropy (via `return_attn=True`) close to log(number of observation tokens, `n_patches + n_proprio`) means keys have gone uniform.
- Per-dimension std of `z_obs` or `z_glob` falling toward zero.

## Interface

```python
class Encoder(Protocol):   # frozen, runs offline
    name: str
    def __call__(self, frames) -> Tensor  # (B, N_m, d_m)

class PerceptionReadout(nn.Module):       # kwm/models/kwm_det/perception.py
    def forward(self, K: Tensor, obs: dict[str, Tensor], return_attn: bool = False) -> tuple[Tensor, Tensor, Tensor | None]:
        """Returns (z_obs (B, n_K, d_K), z_glob (B, n_glob, d_K), attn or None)."""
```

## Open questions

- Single-frame input to V-JEPA 2: repeat the frame, or use a short clip window.
- Whether `perception.n_glob > 0` helps over `n_glob = 0`, and whether feeding proprioception into R helps over visual-only R.
- For stochastic K-WM: should the sample slots query O directly as well? See [samples.md](samples.md).
- Which text or audio encoders to add, and which VLM layers and tokens if a VLM is used.
