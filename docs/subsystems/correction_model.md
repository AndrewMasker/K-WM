# Correction model C

C is the correct step of the filter. It takes P's prediction for the action actually taken and corrects it with the observation that followed, by sampling a new K_s. It never writes K_d.

$$
(\mathbf{K}_{t+1}, \boldsymbol{\pi}_{t+1}) = \mathcal{C}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1})
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: K̂ₜ₊₁ | K_d (N_k × d) and π̂ (N_k × G × C) | Probabilities, not a sample, so R's queries reflect P's full uncertainty |
| In: Oₜ₊₁ | per modality N_m × d_m | Frozen, usually read from the feature cache |
| In: aₜ (optional) | chunk × d_a | Only if knowing what was attempted helps, e.g. to infer friction |
| Out: K_s,ₜ₊₁ | N_k × G × C | Sampled from π, straight-through |
| Out: πₜ₊₁ | N_k × G × C | Kept beside the belief for planning |

## Stages

1. **Look.** The perception readout R (see [perception.md](perception.md)) turns Oₜ₊₁ into Zₜ₊₁, one perception token per knowledge token, with queries built from K̂ₜ₊₁.
2. **Correct.** A head reads (K_d,ₜ₊₁, Zₜ₊₁) per token and outputs G × C logits. A softmax per group with the 1% uniform mix gives π, and K_s is sampled from it.

$$
\boldsymbol{\pi}_{t+1} = \mathrm{head}(\mathbf{K}_{d,t+1}, \mathbf{Z}_{t+1})
$$

The head may let tokens attend to each other (a small transformer over the N_k pairs) so that two tokens can agree on which of them holds an object. A per-token MLP is the simpler first version.

## The rule that defines C

**C writes only K_s.** Information from the observation enters K only through K_s, and reaches K_d one step later through P. The KL terms price only what passes through K_s, so a C that could write K_d would bypass the price, leave K_s unused, and let imagined rollouts drift into states D never saw. In code, C should not have any output that could be added to K_d; the assertion in [knowledge_state.md](knowledge_state.md) checks it.

## Training signals

- **L_rec** on D(Kₜ₊₁): the main signal for C, since K_s is what C contributes to the decoded state.
- **L_rep**: KL(π ‖ sg(π̂)), which keeps C predictable.
- **L_dyn**'s gradient does not reach C (π is under stop-gradient there).
- **L_var** on Z, inside R.
- **L_prop** through whatever part of K the proprioception head reads.

## Missing observations

With no observation, C is skipped and K_s is sampled from π̂. This is the same code path as imagination, which keeps missing-frame handling free.

## Interface

```python
class Corrector(nn.Module):
    def forward(self, kd, pi_hat, obs_tokens, action_chunk=None) -> tuple[Tensor, Tensor]:
        """Returns (ks_next, pi_next). Never returns anything for K_d."""
```

## Open questions

- **Residual on P's logits?** Today the head reads K_d and Z but not π̂, so "add nothing when P is right" must be learned. The alternative is logits_C = logits_P + correction, which makes it the default. Cheap to ablate.
- **Should C get the action?** It is the only place episode-level properties like friction can be inferred.
