# Knowledge state K

**K** is the agent's whole belief about itself and the world, held as an unordered set of continuous tokens. Every other subsystem either writes it (**P** predicts **K̂**, **C** corrects **K̂** into **K**), reads it (the multimodal observation decoder **D** = **D**\_vis + **D**\_prop, planned $L_p$ head **H**, the planner), or is queried by it (**R**). See [../method_overview.md](../method_overview.md) for the full design (and [../stochastic_extension.md](../stochastic_extension.md) for the future stochastic extension).

## Structure

**K** is an unordered set of `n_K` continuous tokens:

$$
\mathbf{K}_t = \{\mathbf{k}_t^{1}, \dots, \mathbf{k}_t^{N_k}\}, \qquad \mathbf{k}_t^{i} \in \mathbb{R}^{d}
$$

| Tensor | Shape | Written by | Notes |
| --- | --- | --- | --- |
| **K̂**ₜ₊₁ | `n_K × d_K` | **P** (`kwm_core/predictor.py`) | Predicted state from **K**ₜ and action chunk aₜ. Normalized |
| **K**ₜ₊₁ | `n_K × d_K` | **C** (`kwm_core/corrector.py`) | Corrected state `norm(K̂ + Δ)` after seeing **O**ₜ₊₁. Normalized |

## Normalization and defaults

Shared defaults (`n_K`, `d_K`, `K_norm`, `init_belief_steps`) live in `KWMCoreConfig` ([`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)). [`kwm/models/kwm_core/norms.py`](../../kwm/models/kwm_core/norms.py) implements three idempotent, parameter-free per-token norms (`K_NORMS`):

- `"rmsnorm"` (`eps=1e-6`, radius √d_K)
- `"layernorm"` (zero mean, unit variance, radius √d_K)
- `"sphericalnorm"` (unit L2 sphere, radius 1)

Omitting learned affine parameters guarantees `norm(K + 0) = K` for zero-initialized residual updates; SimNorm remains an unimplemented variant.

## Invariants

These hold in code and are asserted in [`tests/test_kwm_patch.py`](../../tests/test_kwm_patch.py):

1. **No positional embeddings on token index.** **P** and **C** are permutation-equivariant over **K**, while the multimodal observation decoder **D** (**D**\_vis and **D**\_prop) and planned **H** are permutation-invariant over **K**.
2. **Token identity is kept by in-place update.** Token *i* at *t* is token *i* at *t*+1 through both **P** and **C**; no re-sorting or matching is needed when computing paired distances `d(K̂, K)`.
3. **Every token is normalized** after **P**'s update and after **C**'s update using the same idempotent `K_norm`.

## Initialization

In `KWMBase._init_K` / `init_belief` ([`kwm/models/kwm_core/base.py`](../../kwm/models/kwm_core/base.py)), **K** starts as unlearned standard-normal draws (`torch.randn`) projected onto `K_norm`'s manifold and refined by `init_belief_steps` applications of **C** on **O**₀ so the tokens specialize over multiple rounds of cross-attention and mixing. A learned Gaussian start, per-token learned initial values, single-step initialization (`init_belief_steps = 1`), and multi-frame burn-in remain variants.

## Reading values out

Because **K** is an unordered set, any readout (shared **D**\_prop / `ProprioReadout` in `kwm_core/proprio.py`, **D**\_vis in `kwm_patch/decoder.py`, or **H** / `ObsHead` in `kwm_lp/obs_head.py`) finds its values via learned content queries that cross-attend over **K** (see [decoder.md](decoder.md)).

## Interface

```python
@dataclass
class KWMBelief:              # kwm/models/kwm_core/base.py
    K: Tensor                 # (B, n_K, d_K), normalized knowledge tokens
    extras: dict[str, Any]    # optional per-step diagnostics (delta_K, z_obs, z_glob, attn)
```

## Open questions

- Standard-normal draws + iterative refinement (current `kwm_core`) vs. learned Gaussian vs. per-token learned initial values vs. multi-frame burn-in.
- Which normalization (`rmsnorm`, `layernorm`, `sphericalnorm`, or SimNorm), and the variance-floor threshold `gamma_var` to match it.
