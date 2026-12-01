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
\mathbf{Z}_{t+1} = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1})
$$

1. Add a 2D position embedding and a modality embedding to every observation token, then project each modality to a shared key and value width.
2. Build one query per predicted knowledge token k̂ⁱₜ₊₁. K̂ is P's prediction before any sample is folded in, so each token looks where P expects its content to be.
3. Cross-attention (multi-head) from the N_k queries to all observation tokens. No self-attention among queries at this stage, so each perception token stays tied to its knowledge token.
4. Output one Z token per knowledge token, paired one-to-one with K̂. C's head then lets each sample slot attend over these pairs (see [correction_model.md](correction_model.md)).

R uses the raw (not PCA'd) encoder features as keys and values. The PCA belongs to the target side only.

## Losses that touch R

- **L_var on Z**: per-dimension standard deviation of Z across the batch, per token, kept above a threshold.
- Everything else reaches R only through C.

R is never a training target. No loss compares Z with anything learned.

## Collapse signals specific to R

- Attention entropy close to log(number of observation tokens) means keys have gone uniform.
- Per-dimension std of Z falling toward zero.

## Interface

```python
class Encoder(Protocol):   # frozen, runs offline
    name: str
    def __call__(self, frames) -> Tensor  # (B, N_m, d_m)

class Readout(nn.Module):
    def forward(self, k_hat, obs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Returns (Z of shape (B, N_k, w), attention weights for diagnostics)."""
```

## Open questions

- Single-frame input to V-JEPA 2: repeat the frame, or use a short clip window.
- Should the sample slots query O directly as well? See [samples.md](samples.md).
- Which text or audio encoders to add, and which VLM layers and tokens if a VLM is used.
