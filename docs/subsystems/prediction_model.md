# Prediction model P

P is the predict step of the filter. It rolls the knowledge state forward from a candidate action with no observation, makes the step's sample slots, and gives its probabilities for each slot. Together with F, it is what the planner runs.

$$
(\hat{\mathbf{K}}_{t+1}, \mathbf{Q}_{t+1}, \hat{\boldsymbol{\pi}}_{t+1}) = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t, \boldsymbol{\varepsilon}_{t+1})
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: Kₜ | N_k × d | F's output: C's sample folded in during the real loop, P's own in imagination |
| In: aₜ | one action chunk, (chunk × d_a) | Chunk size is open; Push-T's natural choice is DINO-WM's frameskip of 5 |
| In: εₜ₊₁ | N_s × d | Slot noise for this step, shared with C and F |
| Out: K̂ₜ₊₁ | N_k × d | Residual update, then normalized |
| Out: Qₜ₊₁ | N_s × d | Sample slots (see [samples.md](samples.md)) |
| Out: π̂ₜ₊₁ | N_s × n_g × n_c | P's probabilities per slot and group |

## Stages

1. **Update.** Embed the action chunk as one or more action tokens with a type embedding; knowledge tokens get none, to keep P equivariant over them. A few transformer blocks with self-attention over knowledge and action tokens together (or self-attention over K plus cross-attention or FiLM to the action) give Δk per token, and K̂ₜ₊₁ = norm(Kₜ + Δk). Zero-initialize the last projection so "nothing changes" is the starting behavior.
2. **Slots.** Slot Attention over K̂ₜ₊₁, seeded by εₜ₊₁, gives Qₜ₊₁.
3. **Probabilities.** A head in which each slot attends over K̂ₜ₊₁ outputs n_g × n_c logits per slot, and a softmax per group with the 1% uniform mix gives π̂ₜ₊₁.

The slot and probability stages read only K̂ₜ₊₁ and the noise, not Kₜ or the action directly. Everything P knows about the next outcome is then in K̂ and Q, and C conditions on the same K̂ and Q, so the gap between π̂ and π measures exactly what the observation added.

## Modes

| Mode | Sample folded after this step | Used in |
| --- | --- | --- |
| Real loop | Drawn from C's π | Training and acting |
| Imagination | Drawn from P's π̂ | Planning, L_roll, overshooting, open-loop diagnostics |
| Missing observation | Drawn from P's π̂ | Any step without an observation |

In every mode the sample is folded by the same F, so an imagined rollout follows one coherent branch per step.

## Training signals

P has no loss of its own on imagined observations. It learns from:

- **L_rec** through K̂: the real-loop state is F(K̂, Q, S), so the decoder loss on it trains P's prediction directly, and Slot Attention through F's use of Q.
- **L_dyn**: KL(sg(π) ‖ π̂), which trains the probability head to cover what C sees.
- **L_roll**: best-of-N on long imagined rollouts, low weight.
- **Latent overshooting** if open-loop rollouts drift: the same KL between P's k-step prediction and C's probabilities k steps later, with both made from the same imagined K̂ and noise so the slots match.
- **L_var** on the knowledge tokens.

## Stability measures that live in P

| Measure | Why |
| --- | --- |
| Noise on P's inputs during training | P is trained on states folded from C's samples but rolled out on states folded from its own |
| Residual update with zero-init output | Makes leaving slow properties (friction) alone the default |
| Per-step normalization of K̂ | Stops scale drift over long rollouts |
| Ensemble of P with disagreement penalty (fallback) | Planner exploitation |

## Interface

```python
class Predictor(nn.Module):
    def forward(self, k, action_chunk, eps) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (k_hat, slots, pi_hat)."""
    def probs(self, k_hat, slots) -> Tensor:
        """π̂ from K̂ and Q alone. Used to recompute π̂."""
```

## Open questions

- Action chunk size, and whether a chunk enters as one token or one token per sub-action.
- Input-noise scale and where it is added.
- Number of Slot Attention iterations.
- Depth and width for Push-T. P and F run candidates × worlds × horizon × iterations times per planning step, so their cost sets the planning budget (see [planning.md](planning.md)).
