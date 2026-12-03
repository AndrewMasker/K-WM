# Correction model C

**C** is the correct step of the filter. It reads **P**'s prediction **K̂**ₜ₊₁ for the action actually taken and the observation **O**ₜ₊₁ that followed, and writes a priced residual directly into **K̂**ₜ₊₁. See [../method_overview.md](../method_overview.md) for the full design.

$$
(\mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}) = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \boldsymbol{\Delta}_{t+1} = \mathrm{head}(\hat{\mathbf{K}}_{t+1}, \mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}), \qquad \mathbf{K}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1})
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: **K̂**ₜ₊₁ | `n_K × d_K` | **P**'s prediction (or random normalized start on frame 0) |
| In: **O**ₜ₊₁ | `{"visual": n_patches × visual_dim, "proprio": proprio_dim}` | Frozen visual tokens (cached or from `DinoV2Encoder`) + normalized agent state |
| Out: **K**ₜ₊₁ | `n_K × d_K` | Normalized corrected state `norm(K̂ + Δ)` |
| Out: `delta_K` | `n_K × d_K` | Pre-norm residual, used for skip-detached `L_rep` and `delta_K_norm` logging |
| Out: `z` | `{"z_obs", "z_glob", "attn"}` | Perception readout outputs (`z_obs` for `L_var`; optional `attn` when `return_attn=True`) |

## Architecture (`kwm_core/corrector.py`)

Implemented in `Corrector` ([`kwm/models/kwm_core/corrector.py`](../../kwm/models/kwm_core/corrector.py), configured by `CorrectorConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)) in three stages:

1. **Look:** `PerceptionReadout` (`kwm_core/perception.py`; see [perception.md](perception.md)) returns `z_obs` (one per knowledge token), `z_glob` (`perception.n_glob` global perception tokens), and optional `attn` weights.
2. **Correct:** Concatenate each `(k̂ⁱ, z_obsⁱ)` pair (`2 * d_K`) and project back to `d_K` via one shared `pair_proj` (preserving permutation equivariance over **K**). Add per-slot learned `glob_emb` to `z_glob`, concatenate `[K_tokens, glob_tokens]`, and run a pre-norm self-attention `Transformer` (`corrector.depth` blocks + final LayerNorm). Split off the `n_K` knowledge rows and project through a zero-initialized `out_proj` (weights and bias 0) to get `delta_K`.
3. **Normalize:** Return `(norm(K̂ + delta_K), delta_K, {"z_obs", "z_glob", "attn"})` using the idempotent `K_norm` (`kwm_core/norms.py`).

Because `out_proj` starts at zero and `K_norm` is idempotent, **C** begins as the exact identity on normalized **K̂**. When **P**'s prediction is right, `delta_K` is zero; its size measures the innovation brought in by the observation.

`Corrector` currently takes `(K̂, obs)` only (no action input) and applies no noise before normalizing (`σ = 0`). Setting `perception.n_glob = 0` is supported; passing `aₜ` or adding Gaussian noise `σ ε` before `norm` remain variants.

## Training signals

- **Visual grounding:** `L_rec_viz` directly on `K_closed` in `kwm_patch`; `L_obs` on `K_hat_closed` via BPTT from earlier closed-loop steps in planned `kwm_lp`.
- **Shared proprioception:** `L_prop` directly on `K_closed`.
- **L_rep:** `max(tau, d(sg(K̂), norm(sg(K̂) + delta_K)))` — prices **C**'s correction so it does not encode unpredictable detail, while detaching **K̂** inside the residual skip so `L_rep` never sends an opposing gradient into **P**.
- **L_dyn** and Stage 2 open-loop rollout losses do not backpropagate into **C** (`K_closed` is detached on those paths).
- **L_var:** across-batch standard deviation floor on `K_closed` and `z_obs`.

## Missing observations

With no observation at a step, **C** is skipped and **P**'s prediction stands: **K**ₜ₊₁ = **K̂**ₜ₊₁.

## Interface

```python
class Corrector(nn.Module):               # kwm/models/kwm_core/corrector.py
    def forward(self, K: Tensor, obs: dict, return_attn: bool = False) -> tuple[Tensor, Tensor, dict[str, Tensor | None]]:
        """Returns (K_next, delta_K, {"z_obs", "z_glob", "attn"})."""
```

## Open questions

- **Should C get the action?** It is the only place episode-level properties like friction can be inferred.
- **Noisy correction (`σ > 0`)?** Adding fixed Gaussian noise before `norm` turns the squared token distance into a scaled KL information price if **C** encodes unpredictable detail in tiny displacements.
