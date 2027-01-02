# Prediction model P

**P** is the predict step of the filter. It rolls the knowledge state **K** forward one model step from a candidate action chunk with no observation, and is what open-loop rollouts and the planner search over. See [../method_overview.md](../method_overview.md) for the full design.

$$
\hat{\mathbf{K}}_{t+1} = \mathcal{P}(\mathbf{K}_t, \mathbf{a}_t)
$$

## Inputs and outputs

| | Shape | Notes |
| --- | --- | --- |
| In: **K**ₜ | `n_K × d_K` | Previous belief: **C**'s output in the real loop, **P**'s own output in imagination |
| In: aₜ | `frameskip × action_dim` | Flat chunked action vector (`model_action_dim`, 10 on Push-T) |
| Out: **K̂**ₜ₊₁ | `n_K × d_K` | Zero-initialized residual update, then idempotent `K_norm` |

## Architecture (`kwm_core/predictor.py`)

Implemented in `Predictor` ([`kwm/models/kwm_core/predictor.py`](../../kwm/models/kwm_core/predictor.py), configured by `PredictorConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)):

1. **Action embedding:** `Vec2TokensEmbedding` (`kwm_core/embeddings.py`) maps the flat chunked action via one bias-free linear layer into `predictor.n_A` action tokens of width `d_K`, adding per-token learned `mod_emb`.
2. **Joint self-attention:** Concatenate `[K, A]` (`n_K + n_A` tokens, with no positional or index embeddings on **K**) and run a pre-norm self-attention `Transformer` (`kwm_core/blocks.py`, `predictor.depth` blocks + final LayerNorm).
3. **Zero-initialized residual, train-time noise, and norm:** Split off the `n_K` knowledge rows, project through a zero-initialized `out_proj` (weights and bias 0), add in place to **K**, optionally add train-time Gaussian noise `sigma * eps` (`sigma` is a `@property` computed via `K_noise_sigma` in `kwm_core/norms.py` from `predictor.noise_scale`, `K_norm`, and `d_K`; deterministic in `eval()` mode or when `noise_scale = 0`), and apply the idempotent `K_norm`.

Because `out_proj` starts at zero and `K_norm` is idempotent, **P** starts as the exact identity on normalized **K** in `eval()` mode (or when `noise_scale = 0`) for any action.

**Variants:** one token per env sub-action, cross-attention or FiLM action conditioning instead of joint self-attention, and setting `predictor.noise_scale = 0` to keep closed-loop predictions noiseless while leaving `corrector.noise_scale > 0`.

## Modes

| Mode | Next state after P | Used in |
| --- | --- | --- |
| Real loop | Corrected by **C** (`K_{t+1} = C(K̂_{t+1}, O_{t+1})`) | Training Stage 1 and acting |
| Imagination | **P** applied to its own output (`open_loop_rollout`) | Planning, Training Stage 2, open-loop diagnostics |
| Missing observation | **P**'s prediction stands (`K_{t+1} = K̂_{t+1}`) | Any step without an observation |

## Training signals

**P** learns from:

- **Observation grounding:** `L_prop` (via shared `ProprioReadout` in `kwm_core`) through `K_closed` in both variants; `L_pred_viz` (via `Decoder`, `kwm_patch` default) or `L_obs` (via `ObsHead`, `kwm_lp`) directly through `K_hat_closed`; and optional posterior `L_rec_viz` (`kwm_patch`, off by default in `PatchLossConfig`) through `K_closed`.
- **L_dyn:** paired token distance from `K_hat` to **C**'s detached noiseless corrected mean `sg(norm(K_hat + delta_K))`, floored at `tau`.
- **Open-loop rollouts (Stage 2):** `L_roll_match` (latent overshooting against **C**'s detached noiseless corrected means) and open-loop grounding (`L_roll_prop` in both variants; `L_roll_rec_viz` in `kwm_patch`; `L_roll_obs` in `kwm_lp`).
- **L_var:** across-batch standard deviation floor on `K_closed`.

## Stability measures that live in P

| Measure | Why |
| --- | --- |
| Zero-init residual update | Makes "nothing changes" (preserving static properties like friction) the starting behavior |
| Idempotent per-step `K_norm` | Stops scale drift over long rollouts |
| Train-time Gaussian noise (`predictor.noise_scale`) | Regularizes open-loop rollouts and bounds channel capacity on **P**'s outputs during training (`eval()` stays deterministic) |
| Ensemble of **P** with disagreement penalty (fallback) | Guards against planner exploitation |

## Interface

```python
class Predictor(nn.Module):               # kwm/models/kwm_core/predictor.py
    @property
    def sigma(self) -> float: ...         # norm-adjusted Gaussian noise std (K_noise_sigma)
    def forward(self, K: Tensor, a: Tensor) -> Tensor:
        """Returns K_hat of shape (B, n_K, d_K)."""
```

## Open questions

- Action conditioning variants: `Vec2TokensEmbedding` over the whole chunk (current `kwm_core`) vs. one token per sub-action vs. cross-attention or FiLM.
- Tuning `predictor.noise_scale` (including `0.0` vs. matching `corrector.noise_scale`).
- Depth and width trade-offs for Push-T (`PredictorConfig` holds the starting defaults; **P** runs `candidates × horizon × iterations` times per planning step, so its cost sets the planning budget — see [planning.md](planning.md)).
