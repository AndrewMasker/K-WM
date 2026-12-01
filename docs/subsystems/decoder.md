# Observation decoder D and readout heads

D is the grounding decoder: it must recover the frozen observation tokens O from a knowledge state. It is the main guard against collapse and also the planning cost. Readout heads are smaller content-query decoders that read specific quantities out of K.

## Observation decoder D

For each target observation token, D builds a query from that token's position and modality embedding, attends over the N_k knowledge tokens, and predicts the token's target features.

| | Shape | Notes |
| --- | --- | --- |
| In: K | N_k × d | The folded state F(K̂, Q, S): with C's sample in training, with P's in imagination (planning, L_roll) |
| In: target positions | M query positions | A subset of the 196 patches per step (14×14 for DINOv2 at 196×196) |
| Out | M × p | p = PCA size, 64–128 |

A few cross-attention blocks from queries to K, then an MLP. Queries do not attend to each other, so the cost is linear in M and any subset of positions can be decoded.

### Target

1. Take the cached raw patch tokens Oₜ₊₁.
2. LayerNorm each token with no learned parameters.
3. Project with the fixed PCA basis.
4. Stop-gradient (nothing upstream is trainable, but say it anyway).

Loss is MSE per element. With the LayerNorm, an untrained model starts near 1 per element, which is what the KL weights are set against.

### Which patches per step

M patches per step, half sampled uniformly and half sampled in proportion to how much each patch changed since the last frame (L2 of the normalized features). The uniform half keeps static but relevant content, like the goal region, answerable. In reserve: average 2×2 neighboring patches to go from 196 (14×14) to 49 targets (or 256 to 64 for a 16×16 encoder).

### Uses

| Use | Input state | Target |
| --- | --- | --- |
| L_rec | Kₜ₊₁ = F(K̂, Q, S), S drawn from C's π | Oₜ₊₁ |
| L_roll | Each of N imagined rollouts | Real future observations; only the closest rollout counts |
| Planning cost | Final imagined state | Goal frame's tokens, prepared the same way, 64 patches |
| Diagnostics | Imagined states; one K̂ folded with several samples (fold sensitivity) | Real observations, by horizon; each other |

The planning cost uses the same normalization and PCA as the training target, so the goal is compared in the space D was trained to predict.

## Readout heads

A readout head holds one or more learned queries, attends over K, and regresses a quantity. Content queries are needed because K is a set: no token index carries meaning.

| Head | Target | Trains K? |
| --- | --- | --- |
| Proprioception (L_prop) | Pusher position (Push-T agent state) | Yes |
| Probes | T-block pose, pusher pose | No: stop-gradient on K, linear head, for diagnostics only |
| Goal head (later) | Steps to goal | Open |

D and the heads read only K. They never see K̂, Q, S or the probabilities, so what they decode is what the fold actually wrote.

Probes must be trained under stop-gradient, or they become another grounding loss and stop measuring what K holds on its own.

## Interface

```python
class ObsDecoder(nn.Module):
    def forward(self, k_tokens, positions, modality) -> Tensor:  # (B, M, p)

class ReadoutHead(nn.Module):
    def forward(self, k_tokens) -> Tensor:  # (B, out_dim)
```

## Open questions

- PCA size (64 vs 128) and whether 2×2 pooling is needed.
- Scale of L_prop relative to L_rec.
