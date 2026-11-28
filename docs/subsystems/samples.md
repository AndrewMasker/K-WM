# Sample slots Q and sample tokens S

Samples are how new information, and branching, enter K. They are their own set, separate from K, so their number N_s is independent of N_k. Each step P makes a set of slots Q from its prediction, a sample token is drawn for each slot from C's or P's probabilities, and F folds the samples into K and discards them.

Two problems this subsystem solves: P's slot j and C's slot j must be the same slot, so the KL compares like with like; and a one-hot pick must become something attention can read.

## Shapes

| Item | Shape | Made by | Lifetime |
| --- | --- | --- | --- |
| εₜ₊₁ | N_s × d | Drawn per step | Shared by P, C and F for that step |
| Qₜ₊₁ | N_s × d | P, by Slot Attention over K̂ₜ₊₁ | One step; kept beside the belief for planning |
| π̂ₜ₊₁, πₜ₊₁ | N_s × n_g × n_c | P's and C's heads | Kept beside the state, never folded into it |
| Sₜ₊₁ | N_s × n_g × n_c, one-hot per group | Sampler | One step: folded by F, then discarded |
| Eᵍ | n_c × d, one table per group | Learned | Parameters, shared across slots |

## Slots made from the prediction

$$
\mathbf{Q}_{t+1} = \mathrm{SlotAttn}(\hat{\mathbf{K}}_{t+1}, \boldsymbol{\varepsilon}_{t+1})
$$

1. Draw N_s initial slot vectors from a learned Gaussian, using εₜ₊₁.
2. Refine them for a few iterations of attention over K̂ₜ₊₁, with the softmax taken over slots, so slots compete for different parts of K̂.

Properties that must hold:

- **A true set.** The noise breaks the symmetry between slots, and no slot has an index. N_s is only how many initial slots are drawn, so it can change between runs, grow during training, or differ at test time.
- **P and C agree on the slots by construction.** Both read the same Qₜ₊₁, so π̂ʲ and πʲ are about the same slot and the KL is well defined.
- **The slots carry nothing from the observation.** Q depends only on K̂ and the noise, so F can use Q freely as each sample's identity.

Slot Attention is part of P (see [prediction_model.md](prediction_model.md)) and is trained by every loss that reaches P.

## Sampling

Per slot and group, a one-hot pick is drawn from the probabilities with a 1% uniform mix, so no option ever has zero probability. The gradient is straight-through, so it reaches the probabilities and the embedding tables.

| Loop | Probabilities |
| --- | --- |
| Real loop | C's π |
| Imagination (planning, L_roll, open-loop diagnostics) | P's π̂ |
| Missing observation | P's π̂ |

The sampler takes optional noise so the planner can share random numbers across candidates.

## Embedding a pick

$$
\mathbf{e}^{j} = \sum_{g=1}^{n_g} {\mathbf{E}^{g}}^{\top} \mathbf{s}^{j,g}, \qquad \tilde{\mathbf{s}}^{j} = \mathbf{q}^{j} + \mathbf{e}^{j}
$$

A one-hot pick through its group's table is a lookup. The sum over groups, added to the slot, is an ordinary vector in ℝ^d that F's attention reads like any other token. This embedding is F's first stage (see [fold_model.md](fold_model.md)).

## Defaults

| Setting | Start at |
| --- | --- |
| n_g × n_c | 8 × 16 per slot, 32 bits per slot per step at most |
| N_s | 16, tunable (sweep 8, 16, 32). About four knowledge tokens per slot at N_k = 64; Slot Attention splits poorly over very few tokens |
| Slot Attention iterations | to set, a few |
| Uniform mix | 1% |
| Free bits | 0.0625 nat per slot, 1 nat per step at N_s = 16 (see [training.md](training.md)) |
| Bits per step | at most N_s · n_g · log₂ n_c, 16 × 32 = 512 at the starting sizes |

## Failure modes

| Failure | Sign | Response |
| --- | --- | --- |
| Slot collapse | Several slots have nearly identical probabilities across a batch | Softmax over slots and a few refinement iterations; check the learned Gaussian's spread |
| Too few slots | Every slot is active every step | Raise N_s. Idle slots are expected and make adding slots safe |
| Effectively deterministic | Most groups use one or two of their n_c options | Fewer, wider groups |

How to measure each is in [diagnostics.md](diagnostics.md).

## Interface

```python
class SlotMaker(nn.Module):           # inside P
    def forward(self, k_hat, eps) -> Tensor:       # Q, (B, N_s, d)

def sample(probs, noise=None) -> Tensor:           # one-hot (B, N_s, n_g, n_c), straight-through, 1% mix

class PickEmbedding(nn.Module):        # inside F
    def forward(self, slots, picks) -> Tensor:     # s̃, (B, N_s, d)
```

## Open questions

- How to split the bits per step between N_s, n_g and n_c, and whether the first step should draw more slots.
- Should the slots read the observation directly? C's head reads the perception tokens, which are per knowledge token; letting each slot query O itself would let a slot look for something no knowledge token expected.
- Latent overshooting needs P's k-step slots to match C's; make both from the same imagined K̂ and noise.
