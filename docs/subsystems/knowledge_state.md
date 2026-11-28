# Knowledge state K

K is the agent's whole belief about itself and the world, held as a set of continuous tokens. Every other subsystem either writes it (P predicts K̂, F folds samples into it), reads it (C, D, readout heads, the planner), or is queried by it (R). What could turn out more than one way does not live in K; it enters through the sample tokens described in [samples.md](samples.md).

## Structure

K is an unordered set of N_k continuous tokens:

$$
\mathbf{K}_t = \{\mathbf{k}_t^{1}, \dots, \mathbf{k}_t^{N_k}\}, \qquad \mathbf{k}_t^{i} \in \mathbb{R}^{d}
$$

There is no deterministic/stochastic split inside a token. K is deterministic given its inputs; the branching comes from the samples F folds in each step.

| Field | Shape | Written by | Notes |
| --- | --- | --- | --- |
| K̂ₜ₊₁ | N_k × d | P | The prediction before any sample is folded in. Normalized |
| Kₜ₊₁ | N_k × d | F | K̂ₜ₊₁ with the step's samples folded in. Normalized |
| Qₜ₊₁ (kept beside K) | N_s × d | P (Slot Attention) | The step's sample slots. Needed to fold a different sample into the same K̂ |
| πₜ₊₁ (kept beside K) | N_s × n_g × n_c | C | C's latest probabilities. Not part of the state; planning draws starting worlds from it |
| π̂ₜ₊₁ (recomputable) | N_s × n_g × n_c | P | A function of K̂ and Q, so it never needs storing |

## The belief and one world drawn from it

Folding a sample commits K to one world. The full belief after seeing Oₜ₊₁ is the triple (K̂ₜ₊₁, Qₜ₊₁, πₜ₊₁). Kₜ₊₁ is one world drawn from it.

- The **real loop** carries that one world forward to the next P step.
- The **planner** keeps the triple and draws several starting worlds from it, each a fresh sample from π folded into K̂ by F (see [planning.md](planning.md)).

## Defaults

| Setting | Start at | Where it comes from |
| --- | --- | --- |
| N_k | 64, all active; tunable (sweep 16, 64, 256) | Push-T's pose threshold needs more than one token per object: DINO-WM's single global token scored 0.44 against 0.90 for the patch grid. DINO-WM uses 196 patch tokens of 384 dimensions per frame (a 14×14 grid at 196×196) over 3 frames; 64 is K-WM's own 16×16 grid at 224×224 pooled 2×2, gives Slot Attention enough tokens to split, and stays far cheaper per step than DINO-WM's 588 patch tokens |
| d | to set | Open in the overview |
| Token normalization | to choose: SimNorm, LayerNorm or sphere | Open in the overview. Applied after P's update and after F |
| Initialization | Draws from a learned Gaussian | Per-token learned values are the fallback |

## Invariants

These should hold in code and are worth asserting in tests.

1. **K depends on the observation only through the samples.** Neither P nor F reads O, Z or π as a real number. In a test: hold K̂, Q and S fixed, change O, and check that Kₜ₊₁ does not change.
2. **K never stores probabilities.** Nothing downstream may read π or π̂ as part of the state. Only the sampler and the KL see them.
3. **No positional embeddings on token index.** P, C, F and D must be permutation-equivariant over K. A test: permute the tokens of Kₜ and check that every output over K permutes the same way and outputs over S do not change.
4. **Token identity is kept by in-place update.** Token i at t is token i at t+1, through both P and F; no re-sorting or matching between steps.
5. **Every token is normalized** after P's update and after F.

## Initialization

At the start of an episode the N_k tokens are drawn from a learned Gaussian. The draws differ, which breaks the symmetry an equivariant update would otherwise preserve, and N_k can change without retraining. P makes slots from these tokens, its probabilities say what scenes usually hold, and the first correction on O₀ draws a sample that F folds in. The KL terms apply to this step like any other.

The first step has to bring in the whole scene, and one step adds at most N_s · n_g · log₂ n_c bits, 512 at the starting sizes. Because the slots are a set, the first step can draw more slots than later ones. A burn-in over a few frames and actions can replace the single first step.

Fallback: give each token its own learned initial value. It breaks the symmetry more reliably, but ties N_k to an index.

## Reading values out

K is a set, so a readout head finds its value with a learned content query that attends over K (see [decoder.md](decoder.md)). With a fixed set, per-token losses need no matching. A gated pool, where tokens are switched on and off, is left for multi-object scenes.

## Interfaces

```python
@dataclass
class Belief:
    k_hat: Tensor     # (B, N_k, d), P's prediction
    slots: Tensor     # (B, N_s, d), Q for this step
    pi: Tensor        # (B, N_s, n_g, n_c), C's probabilities

def initial_tokens(batch_size, n_k, noise=None) -> Tensor  # draws from the learned Gaussian, (B, N_k, d)
```

The world the real loop carries forward is a plain tensor K of shape (B, N_k, d).

## Open questions

- Noise or per-token learned initial values (see above).
- Which normalization, and the variance-floor threshold to match it. A floor too high for the normalization forces noise into tokens that hold something truly constant, such as Push-T's fixed goal.
- After the fold, a confident pick and a lucky draw look the same. See the overview's first design question and the occlusion test in [diagnostics.md](diagnostics.md).
