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
3. **Noise and normalize:** In `train()` mode when `corrector.noise_scale > 0`, add `sigma * eps` before normalizing (`sigma` is a `@property` computed via `K_noise_sigma` in `kwm_core/norms.py` so the angular noise level matches across `rmsnorm`, `layernorm`, and `sphericalnorm`; `eval()` mode is deterministic). Then apply the idempotent `K_norm` and return `(K_next, delta_K, {"z_obs", "z_glob", "attn"})`.

Because `out_proj` starts at zero and `K_norm` is idempotent, **C** begins as the exact identity on normalized **K̂** in `eval()` mode (or when `noise_scale = 0`). When **P**'s prediction is right, `delta_K` is zero; its size measures the innovation brought in by the observation, and the train-time noise turns `L_rep` into an information price.

`Corrector` takes `(K̂, obs)` only (no action input); setting `perception.n_glob = 0` is supported, and passing `aₜ` remains a variant.

## Training signals

- **Visual grounding:** `L_rec_viz` directly on `K_closed` in `kwm_patch` (default in `PatchLossConfig`; optional `L_pred_viz` on `K_hat_closed` reaches **C** through **P**, and optional `L_init_rec_viz` anchors **K**₀ only); `L_obs` on `K_hat_closed` via BPTT from earlier closed-loop steps in `kwm_lp`.
- **Proprioception grounding:** `L_prop` (via shared **D**\_prop / `ProprioReadout` in `kwm_core`) directly on `K_closed` across both `kwm_patch` and `kwm_lp`.
- **L_rep:** `max(tau, d(sg(K̂), norm(sg(K̂) + delta_K)))` — prices **C**'s noiseless mean correction while detaching **K̂** inside the residual skip so `L_rep` never sends an opposing gradient into **P**; the noisy sample `K_next` flows forward into subsequent steps and readouts.
- **L_dyn** does not backpropagate into **C** (`K_rep` is detached). Stage 2 open-loop rollout losses also stay detached from **C** when `loss.detach_rollout_start` is true (`CoreLossConfig`), or flow back through the rollout start states `K_closed[:, start_index]` into **C** and **K**₀ when set to false.
- **L_var:** across-batch standard deviation floor on `K_closed` and `z_obs`.

## Missing observations

With no observation at a step, **C** is skipped and **P**'s prediction stands: **K**ₜ₊₁ = **K̂**ₜ₊₁.

## Interface

```python
class Corrector(nn.Module):               # kwm/models/kwm_core/corrector.py
    @property
    def sigma(self) -> float: ...         # norm-adjusted Gaussian noise std (K_noise_sigma)
    def forward(self, K: Tensor, obs: dict, return_attn: bool = False) -> tuple[Tensor, Tensor, dict[str, Tensor | None]]:
        """Returns (K_next, delta_K, {"z_obs", "z_glob", "attn"})."""
```

## Open questions

- **Should C get the action?** It is the only place episode-level properties like friction can be inferred.
- **Tuning `corrector.noise_scale`:** sweeping `noise_scale` (including `0.0` vs. larger values) to balance information-bottleneck strength against long-term memory retention.
