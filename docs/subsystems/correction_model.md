# Correction model C

C is the correct step of the filter. It reads P's prediction for the action actually taken, the step's slots, and the observation that followed, and gives its probabilities for each slot. It outputs only probabilities: a sample is drawn from them and F writes it into K.

$$
\boldsymbol{\pi}_{t+1} = \mathcal{C}(\hat{\mathbf{K}}_{t+1}, \mathbf{Q}_{t+1}, \mathbf{O}_{t+1}), \qquad \mathbf{S}_{t+1} \sim \boldsymbol{\pi}_{t+1}
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: K̂ₜ₊₁ | N_k × d | P's prediction, before any sample is folded in |
| In: Qₜ₊₁ | N_s × d | The same slots P used, so π and π̂ are about the same slots |
| In: Oₜ₊₁ | per modality N_m × d_m | Frozen, usually read from the feature cache |
| In: aₜ (optional) | chunk × d_a | Only if knowing what was attempted helps, e.g. to infer friction |
| Out: πₜ₊₁ | N_s × n_g × n_c | Kept beside the belief for planning |

## Stages

1. **Look.** The perception readout R (see [perception.md](perception.md)) turns Oₜ₊₁ into Zₜ₊₁, one perception token per knowledge token, with queries built from K̂ₜ₊₁.
2. **Correct.** A head in which each slot attends over the predicted knowledge tokens and their perception tokens outputs n_g × n_c logits per slot. A softmax per group with the 1% uniform mix gives π.

$$
\boldsymbol{\pi}_{t+1} = \mathrm{head}(\mathbf{Q}_{t+1}, \hat{\mathbf{K}}_{t+1}, \mathbf{Z}_{t+1})
$$

A simple first version of the head: cross-attention from each slot to the N_k pairs [k̂ⁱ ‖ zⁱ], then an MLP to logits. It must be permutation-equivariant over slots and invariant over knowledge tokens.

## The rule that defines C

**C outputs only probabilities.** It has no way to change K except by choosing the sample. A ball C is sure of becomes a confident pick in some slot, and F writes it into K at once. The KL terms price only what passes through the samples, so a C that could write K directly would bypass the price, leave the samples unused, and let imagined rollouts drift into states D never saw. In code, C's forward returns π and nothing else; the invariant test in [knowledge_state.md](knowledge_state.md) checks that K does not depend on O except through S.

When P's prediction is right, π matches π̂ and C adds nothing; the difference between them is C's correction, in the spirit of the Kalman update.

## Training signals

- **L_rec** on D(F(K̂, Q, S)): reaches C through the straight-through sample. This is C's main signal.
- **L_rep**: KL(π ‖ sg(π̂)), which keeps C predictable.
- **L_dyn**'s gradient does not reach C (π is under stop-gradient there).
- **L_var** on Z, inside R.
- **L_prop** through whatever part of K the proprioception head reads.

## Missing observations

With no observation, C is skipped and the sample is drawn from π̂. This is the same code path as imagination, which keeps missing-frame handling free.

## Deterministic implementation (`kwm_det`)

In deterministic K-WM (no sample slots or fold model; see [../det_method_overview.md](../det_method_overview.md)), `Corrector` ([`kwm/models/kwm_det/corrector.py`](../../kwm/models/kwm_det/corrector.py), configured by `CorrectorConfig` in [`kwm/models/kwm_det/config.py`](../../kwm/models/kwm_det/config.py)) writes a priced residual directly into K̂ in three stages:

1. **Look:** `PerceptionReadout` (`perception.py`) returns `z_obs` (one per knowledge token), `z_glob` (`n_glob` global perception tokens), and optional `attn` weights (`return_attn=True`).
2. **Correct:** Concatenate each `(k̂ⁱ, z_obsⁱ)` pair (`2 * d_K`) and project back to `d_K` via one shared `pair_proj` (its bias serves as the K-pair type offset, preserving permutation equivariance over K). Add per-slot learned `glob_emb` to `z_glob`, concatenate `[K_tokens, glob_tokens]`, and run a pre-norm self-attention `Transformer` (`corrector.depth` blocks + final LayerNorm). Split off the `n_K` knowledge rows and project through a zero-initialized `out_proj` (weights and bias 0) to get `delta_K`.
3. **Normalize:** Return `(norm(K̂ + delta_K), delta_K, {"z_obs", "z_glob", "attn"})` using the idempotent `K_norm` (`norms.py`).

`Corrector` currently takes `(K̂, obs)` only (no action input) and applies no noise before normalizing (`σ = 0`). Setting `perception.n_glob = 0` is supported; passing `aₜ` or adding Gaussian noise `σ ε` before `norm` remain variants/potential changes.

## Interface

```python
class Corrector(nn.Module):               # stochastic K-WM (design)
    def forward(self, k_hat, slots, obs_tokens, action_chunk=None) -> Tensor:
        """Returns pi of shape (B, N_s, n_g, n_c). Nothing else."""

class DetCorrector(nn.Module):            # kwm/models/kwm_det/corrector.py (Corrector)
    def forward(self, K: Tensor, obs: dict, return_attn: bool = False) -> tuple[Tensor, Tensor, dict[str, Tensor | None]]:
        """Returns (K_next, delta_K, {"z_obs", "z_glob", "attn"})."""
```

## Open questions

- **Residual on P's logits?** (stochastic K-WM) The head reads K̂, Q and Z but not π̂, so "add nothing when P is right" must be learned. The alternative is logits_C = logits_P + correction, which makes it the default. Cheap to ablate.
- **Should C get the action?** It is the only place episode-level properties like friction can be inferred.
- **Should the slots read O directly?** (stochastic K-WM) See [samples.md](samples.md).
