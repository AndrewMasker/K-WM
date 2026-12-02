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

For stochastic K-WM, starting sizes (N_k, d) are in the [method overview](../method_overview.md), under **Sizes** and "K is a set, with a fixed number of tokens", with d and token normalization still open.

For deterministic K-WM, `n_K`, `d_K`, `K_norm` and `init_belief_steps` live in `KWMDetConfig` ([`kwm/models/kwm_det/config.py`](../../kwm/models/kwm_det/config.py)). [`kwm/models/kwm_det/norms.py`](../../kwm/models/kwm_det/norms.py) implements three idempotent, parameter-free per-token norms (`K_NORMS`): `"rmsnorm"` (`eps=1e-6`, radius √d_K), `"layernorm"` (zero mean, unit variance, radius √d_K), and `"sphericalnorm"` (unit L2 sphere, radius 1). Omitting learned affine parameters guarantees `norm(K + 0) = K` for zero-initialized residual updates; SimNorm remains an unimplemented variant.

## Invariants

These should hold in code and are worth asserting in tests.

1. **K depends on the observation only through the samples** (stochastic K-WM). Neither P nor F reads O, Z or π as a real number. In a test: hold K̂, Q and S fixed, change O, and check that Kₜ₊₁ does not change. (In deterministic K-WM, C writes a priced residual Δ directly into K̂ instead; see [../det_method_overview.md](../det_method_overview.md).)
2. **K never stores probabilities.** Nothing downstream may read π or π̂ as part of the state. Only the sampler and the KL see them.
3. **No positional embeddings on token index.** P, C, F and D must be permutation-equivariant over K (and D permutation-invariant over K). A test: permute the tokens of Kₜ and check that every output over K permutes the same way and outputs over S (or `z_glob` / D's outputs) do not change.
4. **Token identity is kept by in-place update.** Token i at t is token i at t+1, through both P and F (or C in deterministic K-WM); no re-sorting or matching between steps.
5. **Every token is normalized** after P's update and after F (or C in deterministic K-WM).

## Initialization

In the stochastic K-WM design, at the start of an episode the N_k tokens are drawn from a learned Gaussian. The draws differ, which breaks the symmetry an equivariant update would otherwise preserve, and N_k can change without retraining. P makes slots from these tokens, its probabilities say what scenes usually hold, and the first correction on O₀ draws a sample that F folds in. The KL terms apply to this step like any other.

The first step has to bring in the whole scene, and one step adds at most N_s · n_g · log₂ n_c bits, 512 at the starting sizes. Because the slots are a set, the first step can draw more slots than later ones. A burn-in over a few frames and actions can replace the single first step.

In deterministic K-WM (`KWMDet.init_belief` in [`kwm/models/kwm_det/model.py`](../../kwm/models/kwm_det/model.py)), K starts from unlearned standard-normal draws (`torch.randn`) and runs `Corrector` iteratively `init_belief_steps` times on O₀ so the tokens specialize over multiple rounds of cross-attention and mixing. A learned Gaussian start, single-step initialization (`init_belief_steps = 1`), and multi-frame burn-in remain variants.

Fallback for both variants: give each token its own learned initial value. It breaks the symmetry more reliably, but ties N_k to an index.

## Reading values out

K is a set, so a readout head finds its value with a learned content query that attends over K (see [decoder.md](decoder.md)). With a fixed set, per-token losses need no matching. A gated pool, where tokens are switched on and off, is left for multi-object scenes.

## Interfaces

```python
@dataclass
class Belief:                 # stochastic K-WM (design)
    k_hat: Tensor             # (B, N_k, d), P's prediction
    slots: Tensor             # (B, N_s, d), Q for this step
    pi: Tensor                # (B, N_s, n_g, n_c), C's probabilities

@dataclass
class KWMDetBelief:           # deterministic K-WM (kwm/models/kwm_det/model.py)
    K: Tensor                 # (B, n_K, d_K), normalized knowledge tokens
    extras: dict[str, Any]    # caller-owned metadata

def initial_tokens(batch_size, n_k, noise=None) -> Tensor  # stochastic design: draws from the learned Gaussian, (B, N_k, d)
```

The world the real loop carries forward is a plain tensor K of shape (B, N_k, d).

## Open questions

- Standard-normal draws + iterative refinement (current `kwm_det`) vs. learned Gaussian vs. per-token learned initial values vs. multi-frame burn-in.
- Which normalization (`rmsnorm`, `layernorm`, `sphericalnorm`, or SimNorm), and the variance-floor threshold to match it. A floor too high for the normalization forces noise into tokens that hold something truly constant, such as Push-T's fixed goal.
- After the fold (stochastic K-WM), a confident pick and a lucky draw look the same. See the overview's first design question and the occlusion test in [diagnostics.md](diagnostics.md).
