# Observation decoder D and readout heads

D is the grounding decoder: it must recover the frozen observation tokens O from a knowledge state. It is the main guard against collapse and also the planning cost. Readout heads are smaller content-query decoders that read specific quantities out of K.

## Observation decoder D

For each target observation token, D builds a query from that token's position and modality embedding, attends over the N_k knowledge tokens, and predicts the token's target features.

In deterministic K-WM (`Decoder` in [`kwm/models/kwm_det/decoder.py`](../../kwm/models/kwm_det/decoder.py), configured by `DecoderConfig` in [`kwm/models/kwm_det/config.py`](../../kwm/models/kwm_det/config.py)), D decodes **both visual patches and proprioception** through one shared cross-attention transformer trunk with separate per-modality linear output heads:

| | Shape | Notes |
| --- | --- | --- |
| In: K | N_k × d_K | Corrected state Kₜ₊₁ in deterministic K-WM, or folded state F(K̂, Q, S) in stochastic K-WM (with P's own rollout in imagination) |
| In: `patch_idx` (optional) | `None`, 1D `(M,)`, or 2D `(B, M)` | Indices into the 196 visual patches (14×14 for DINOv2 at 196×196); `None` decodes all patches |
| Out: `"visual"` | n_vis × d_viz | Full frozen feature width (`visual_dim`, 384 for DINOv2 ViT-S/14) in `kwm_det`; PCA width `p` (64–128) is a variant |
| Out: `"proprio"` | d_proprio | Single-frame agent state (position and velocity on Push-T), read by one learned content query `proprio_emb` |

Visual queries come from D's own `PatchPositionEmbedding` (separate from R's, at width `decoder.d_dec`) and are concatenated with `proprio_emb` (`(1, 1, d_dec)`). A pre-norm cross-attention `Transformer` (`decoder.depth` blocks of cross-attention into `x_kv = K` + GELU MLP, followed by a final LayerNorm; `decoder.d_dec` may differ from `d_K`) runs with **no self-attention among queries**, so visual and proprio queries never interfere, cost is linear in `n_vis`, and subsampled decodes via `patch_idx` match full decodes identically. Separate linear heads (`visual_head`, `proprio_head`) project to each modality's output space.

### Target

In `kwm_det`, `Decoder.visual_head` predicts full `visual_dim` (384) features directly (no PCA layer in `Decoder`), and `KWMDet.visual_target` ([`model.py`](../../kwm/models/kwm_det/model.py)) shapes the real tokens before every comparison. The target-shaping pipeline (with PCA as a variant/potential change if full-dim reconstruction wastes capacity):

1. Take the cached raw patch tokens Oₜ₊₁.
2. Optionally LayerNorm each token with no learned parameters (implemented as `decoder.viz_target_layernorm`, on by default) (so an untrained MSE loss starts near 1 per element, matching the scale the KL/distance weights assume).
3. **Variant:** project with a fixed per-dataset PCA basis (64–128 components fitted on the training split), shrinking `visual_head`'s output width accordingly.
4. Stop-gradient (nothing upstream is trainable, but say it anyway).

Loss is MSE per element.

### Which patches per step

`Decoder.forward` accepts `patch_idx` as `None` (all patches), 1D `(M,)` (one shared subset across the batch, e.g. planning cost), or 2D `(B, M)` (a different subset per example). In training, `KWMDet.decode_random_patches` decodes `loss.n_rec_patches` (M) patches per state, chosen uniformly at random. The plan is to sample half of them in proportion to how much each patch changed since the last frame (L2 of the normalized features), which is not implemented yet. The uniform half keeps static but relevant content, like the goal region, answerable. In reserve: average 2×2 neighboring patches to go from 196 (14×14) to 49 targets (or 256 to 64 for a 16×16 encoder).

### Uses

| Use | Input state | Target |
| --- | --- | --- |
| L_rec / L_prop | Kₜ₊₁ (corrected in `kwm_det`, or F(K̂, Q, S) with S ~ π in stochastic K-WM) | Oₜ₊₁ (`"visual"` at `patch_idx` and `"proprio"`) |
| L_roll | Imagined rollout(s) (one in `kwm_det`, best of N in stochastic K-WM) | Real future observations |
| Planning cost | Final imagined state | Goal frame's visual tokens (all 196 patches for DINO-WM parity, or a fixed 1D `patch_idx` subset), plus optionally goal proprioception |
| Diagnostics | Imagined states; one K̂ folded with several samples (fold sensitivity in stochastic K-WM) | Real observations, by horizon; each other |

The planning cost uses the same target preprocessing (normalization and, if enabled, PCA) as training, so the goal is compared in the space D was trained to predict.

## Readout heads

A readout head holds one or more learned queries, attends over K, and regresses a quantity. Content queries are needed because K is a set: no token index carries meaning.

| Head | Target | Trains K? |
| --- | --- | --- |
| Proprioception (L_prop) | Agent state (position and velocity on Push-T). Implemented inside `Decoder` via `proprio_emb` + `proprio_head` in `kwm_det`; a standalone `ReadoutHead` is a variant | Yes |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear head, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

D and the heads read only K. They never see K̂, Q, S or the probabilities, so what they decode is what C (or F) actually wrote.

Probes must be trained under stop-gradient, or they become another grounding loss and stop measuring what K holds on its own.

## Interface

```python
class Decoder(nn.Module):                 # kwm/models/kwm_det/decoder.py
    def forward(self, K: Tensor, patch_idx: Tensor | None = None) -> dict[str, Tensor]:
        """Returns {"visual": (B, n_vis, d_viz), "proprio": (B, d_proprio)}."""

class ReadoutHead(nn.Module):             # standalone variant / probes / future goal head
    def forward(self, k_tokens) -> Tensor:  # (B, out_dim)
```

## Open questions

- Full `visual_dim` targets vs. fixed PCA (64 vs. 128), and whether 2×2 pooling is needed.
- Shared cross-attention trunk for proprioception (current `kwm_det` implementation) vs. a standalone proprioception readout head.
- Scale of L_prop relative to L_rec.
