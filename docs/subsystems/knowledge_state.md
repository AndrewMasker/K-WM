# Knowledge state K

K is the agent's whole belief about itself and the world. Every other subsystem either writes it (P writes K_d, C writes K_s), reads it (D, readout heads, the planner), or is queried by it (R).

## Structure

K is an unordered set of N_k tokens. Token i at step t is

$$
\mathbf{k}_t^{i} = [\,\mathbf{k}_{d,t}^{i} \mid \mathbf{k}_{s,t}^{i}\,], \quad \mathbf{k}_{d,t}^{i} \in \mathbb{R}^{d}, \quad \mathbf{k}_{s,t}^{i} \in \{0,1\}^{G \times C}
$$

with each of the G rows of k_s one-hot.

| Field | Shape | Written by | Notes |
| --- | --- | --- | --- |
| K_d | N_k × d | P only | Normalized after every P step |
| K_s | N_k × G × C | C (real loop) or P's sample (imagination, missing observations) | One-hot per group; straight-through gradient |
| π (kept beside K) | N_k × G × C | C | C's latest probabilities. Not part of the state, but carried with the current belief because planning samples starting K_s from it |
| π̂ (recomputable) | N_k × G × C | P | A function of K_d alone, so it never needs storing |

**Token embedding for downstream models.** P, C, D and the readout heads see a token as the concatenation of K_d and the flattened K_s (G·C values), projected to the model width. Whether K_s is embedded by a per-group lookup table instead of a linear map over the one-hot is an implementation choice; the lookup is equivalent and cheaper.

## Defaults

| Setting | Start at | Where it comes from |
| --- | --- | --- |
| N_k | 4–8, all active | Push-T needs the agent, the T block and the goal, with spares |
| d | to set | Open in the overview |
| G × C | 8 × 16 | 32 bits per token per step at most |
| Uniform mix in sampling | 1% | DreamerV3 |
| K_d normalization | to choose: SimNorm, LayerNorm or sphere | Open in the overview |

## Invariants

These should hold in code and are worth asserting in tests.

1. **C never changes K_d.** K_d in K̂ₜ₊₁ and Kₜ₊₁ are the same tensor.
2. **The token stores a sample, never probabilities.** Nothing downstream of K may read π or π̂ as part of the state, except R's queries (which read π̂ by design) and the planner's starting-state sampler (which reads π).
3. **No positional embeddings on token index.** P and C must be permutation-equivariant over tokens. A test: permute the tokens of Kₜ and of the initial values, and check that outputs permute the same way.
4. **Token identity is kept by in-place update.** Token i at t is token i at t+1; no re-sorting or matching between steps.
5. **Every option keeps nonzero probability** because of the uniform mix.

## Initialization

Each token slot has its own learned initial K_d, which breaks the symmetry between otherwise identical tokens. P's probabilities from that K_d are the prior over what scenes usually hold. The first C step on O₀ samples the first K_s, and the KL terms apply to that step like any other. An optional burn-in over a few frames and actions can replace the single first step.

## Interfaces

```python
@dataclass
class KState:
    kd: Tensor        # (B, N_k, d)
    ks: Tensor        # (B, N_k, G, C), one-hot with straight-through gradient
    pi: Tensor | None # (B, N_k, G, C), C's probabilities, None in imagination

def initial_state(batch_size) -> Tensor  # learned K_d for each slot, (B, N_k, d)
def sample_ks(probs, noise=None) -> Tensor  # one-hot sample with 1% uniform mix; noise lets the planner share random numbers
```

`sample_ks` takes optional noise so the planner can reuse the same random numbers across candidates (see [planning.md](planning.md)).

## Open questions

- How should a readout or downstream model tell a confident pick from a lucky draw? Passing each group's entropy beside the sample is the cheapest option to try (see the overview's first design question).
- G and C: fewer, wider groups if option usage shows most groups stuck on one or two options.
