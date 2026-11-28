# Prediction model P

P is the predict step of the filter. It rolls the knowledge state forward from a candidate action with no observation, and it is the only learned model the planner runs.

$$
(\mathbf{K}_{d,t+1}, \hat{\boldsymbol{\pi}}_{t+1}) = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t)
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: Kₜ | K_d (N_k × d) and K_s (N_k × G × C) | K_s is C's sample in the real loop, or P's own sample in imagination |
| In: aₜ | one action chunk, (chunk × d_a) | Chunk size is open; Push-T's natural choice is DINO-WM's frameskip of 5 |
| Out: K_d,ₜ₊₁ | N_k × d | Residual update, then normalized |
| Out: π̂ₜ₊₁ | N_k × G × C | Computed from K_d,ₜ₊₁ only |

## Architecture

1. **Embed.** Each token becomes [K_d ‖ embed(K_s)] projected to width w. The action chunk is flattened and projected to one or more action tokens of width w. Action tokens get a type embedding; knowledge tokens get none, to keep P equivariant over them.
2. **Mix.** A few transformer blocks with self-attention over knowledge tokens and action tokens together, no positional embeddings on the knowledge tokens. An alternative with the same properties is self-attention over K plus cross-attention to the action, or FiLM conditioning on the action.
3. **Residual update of K_d.** Each knowledge token's output gives Δk_d, and K_d,ₜ₊₁ = norm(K_d,ₜ + Δk_d). Zero-initialize the last projection so "nothing changes" is the starting behavior.
4. **Prior head.** A per-token MLP on K_d,ₜ₊₁ alone gives G × C logits, then a softmax per group with the 1% uniform mix.

The prior head must not see Kₜ, K_s or the action directly. If it did, information could reach π̂ without passing through K_d, and "everything P knows is in K_d" would no longer hold.

## Modes

| Mode | K_s for the next step | Used in |
| --- | --- | --- |
| Real loop | C's sample from π | Training and acting |
| Imagination | P's sample from π̂ | Planning, L_roll, overshooting, open-loop diagnostics |
| Missing observation | P's sample from π̂ | Any step without an observation |

## Training signals

P has no loss of its own on imagined observations. It learns from:

- **L_rec** through K_d: C never changes K_d, so the decoder loss on C's state trains P's prediction of K_d directly.
- **L_dyn**: KL(sg(π) ‖ π̂), which trains the prior head to cover what C sees.
- **L_roll**: best-of-N on long imagined rollouts, low weight.
- **Latent overshooting** if open-loop rollouts drift: the same KL between P's k-step prediction and C's probabilities k steps later.

## Stability measures that live in P

| Measure | Why |
| --- | --- |
| Noise on P's inputs during training | P is trained on C's states but rolled out on its own |
| Residual update with zero-init output | Makes leaving slow properties (friction) alone the default |
| Per-step normalization of K_d | Stops scale drift over long rollouts |
| Ensemble of P with disagreement penalty (fallback) | Planner exploitation |

## Interface

```python
class Predictor(nn.Module):
    def forward(self, kd, ks, action_chunk) -> tuple[Tensor, Tensor]:
        """Returns (kd_next, pi_hat_next)."""
    def prior(self, kd) -> Tensor:
        """π̂ from K_d alone. Used for the initial state and for recomputing π̂."""
```

## Open questions

- Action chunk size, and whether a chunk enters as one token or one token per sub-action.
- Input-noise scale and where it is added (K_d only, or K_d and the K_s embedding).
- Depth and width for Push-T. P runs candidates × worlds × horizon × iterations times per planning step, so its cost sets the planning budget (see [planning.md](planning.md)).
