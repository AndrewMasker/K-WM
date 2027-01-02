# Training

Training runs on windows of `loss.window_len` frames (`train_window()`) through the model-agnostic loop in [`kwm/train.py`](../../kwm/train.py), backpropagating through the entire window. Every window starts from a fresh **K**₀ (`_init_K`). See [../method_overview.md](../method_overview.md#shared-filter-objective-kwmbase_run_filter_losses) for the equations and rationale.

## Objective

All K-WM variants share the core filter objective computed in `KWMBase._run_filter_losses` ([`kwm/models/kwm_core/base.py`](../../kwm/models/kwm_core/base.py), configured by `CoreLossConfig` in [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)), and add their own observation grounding loss on top of the returned `FilterRollout`:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{core}} + \mathcal{L}_{\mathrm{ground}}
$$

### Shared filter & proprioception terms (`kwm_core`, `CoreLossConfig`)

| Logged term | Weight key | Computed as | Trains |
| --- | --- | --- | --- |
| `L_prop` | `loss.l_prop` | `mse(D_prop(K_closed), obs["proprio"])` (float32, K₀ included) | **D**\_prop, **P**, **C**, **R** |
| `L_dyn` | `loss.l_dyn` | `mean(max(tau, d(K_hat_closed, sg(K_rep))))` | **P** (against **C**'s noiseless corrected mean) |
| `L_rep` | `loss.l_rep` | `mean(max(tau, d(sg(K_hat_closed), norm(sg(K_hat_closed) + delta_K))))` | **C** (skip detached from **P**) |
| `L_var` | `loss.l_var` | `var_floor(K_closed) + var_floor(z_obs)` against `gamma_var` (0 if B < 2) | **P**, **C**, **R** |
| `L_roll_match` | `loss.l_roll_match` | `mean(max(tau, d(K_open, sg(K_rep[target_index - 1]))))` | **P**, **C**, **K**₀ (**P** only when `loss.detach_rollout_start=true`) |
| `L_roll_prop` | `loss.l_roll_prop` | `mse(D_prop(K_open), obs_open["proprio"])` (float32, 0 if `rollout_steps == 0`) | **D**\_prop, **P**, **C**, **K**₀ (**D**\_prop & **P** only when `loss.detach_rollout_start=true`) |

Diagnostics logged alongside the loss terms: `d_dyn`, `d_rep` (paired distance before the `tau` floor), and `delta_K_norm` (mean per-token size of **C**'s pre-norm correction).

### Visual grounding terms (`kwm_patch` vs. `kwm_lp`)

- **Frozen-target patch grounding (`kwm_patch`, implemented in `KWMPatch.loss` / `PatchLossConfig` with `Decoder`):**
  - `L_pred_viz` (`loss.l_pred_viz`): one-step predictive MSE between **D**\_vis(`K_hat_closed`, `patch_idx`) and `visual_target(obs["visual"][:, 1:])` on `loss.n_rec_patches` distinct random patches per state (default in `PatchLossConfig`; trains **D**\_vis, **P**, and earlier **C** / **R** steps without a direct posterior shortcut on `t >= 1`).
  - `L_init_rec_viz` (`loss.l_init_rec_viz`): `t = 0`-only reconstruction MSE between **D**\_vis(`K_closed[:, :1]`, `patch_idx`) and `visual_target(obs["visual"][:, :1])` anchoring `init_belief` without adding a posterior shortcut on `t >= 1` (on by default in `PatchLossConfig`; skipped when zero).
  - `L_rec_viz` (`loss.l_rec_viz`): optional posterior reconstruction MSE between **D**\_vis(`K_closed`, `patch_idx`) and `visual_target(obs["visual"])` (off by default in `PatchLossConfig`; skips the decoder pass when zero).
  - `L_roll_rec_viz` (`loss.l_roll_rec_viz`): the same on `K_open` against `obs_open["visual"]` (0 when `rollout_steps == 0`).
- **Learned-target $L_p$ visual grounding (`kwm_lp`, implemented in `KWMLp.loss` / `LpLossConfig` with visual-only `TargetEncoder` and `ObsHead`; see [lp_grounding.md](lp_grounding.md)):**
  - Drops the visual patch decoder **D**\_vis while sharing **D**\_prop (`L_prop`, `L_roll_prop`) from `kwm_core`.
  - `L_obs` (`loss.l_obs`): elementwise MSE (`KWMLp.target_dist`) between **H**(`K_hat_closed`) and stateless visual **e** = **E**(`obs["visual"][:, 1:]`).
  - `L_roll_obs` (`loss.l_roll_obs`): elementwise MSE between **H**(`K_open`) and live matching `e[:, target_index - 1]` at each open-loop step (0 when `rollout_steps == 0`).
  - `L_rdmreg` (`loss.l_rdmreg`): per-timestep random-slice + axis-aligned exact-quantile 1D 2-Wasserstein RDMReg on stateless **e** (`0` when `B < 2`). Logged alongside `L_rdmreg_slice`, `L_rdmreg_axis`, and active-coordinate fractions `e_l0` and `e_hat_l0`.

## Two-stage loop

1. **Stage 1 (closed loop):** Encode the window, initialize **K**₀ via `init_belief_steps` applications of **C** on **O**₀, then alternate **P** and **C** for `T - 1` steps to produce `K_closed`, `K_hat_closed`, `z_obs`, and `delta_K`. Compute `L_prop`, `L_dyn`, `L_rep`, and `L_var`.
2. **Stage 2 (open loop):** When `loss.rollout_steps > 0`, pick chunk starts every `loss.rollout_stride` frames, keep `K_closed[:, start_index]` live by default (or detach it when `loss.detach_rollout_start` is true in `CoreLossConfig`), roll **P** alone for `rollout_steps` with the executed actions (all chunks folded into one batch), and compute `L_roll_match` and `L_roll_prop`.
3. **Visual grounding:** Subclass computes its visual grounding terms on the returned `FilterRollout` (`K_closed`, `K_hat_closed`, `K_open` all keep their autograd graphs; `K_open`'s start states are detached only when `loss.detach_rollout_start` is true)—`L_pred_viz`, `L_init_rec_viz`, optional `L_rec_viz`, and `L_roll_rec_viz` in `KWMPatch.loss`, or `L_obs`, `L_roll_obs`, and `L_rdmreg` in `KWMLp.loss`.

## Optimization

`KWMBase.configure_optimizers` ([`kwm/models/kwm_core/base.py`](../../kwm/models/kwm_core/base.py)) builds one AdamW optimizer with `weight_decay` applied to linear/convolution weights only (biases, norms, and learned query/modality parameters stay at `0.0`). `KWMBase.optimization_settings` passes `grad_clip`, `warmup_steps`, and `lr_schedule` (`"constant"` or `"cosine"`, stateless in step count so `train.resume` continues on the exact schedule) to [`kwm/train.py`](../../kwm/train.py). Defaults live in `KWMCoreConfig` ([`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)).

## Running it

```bash
uv run python -m kwm.train experiment=kwm_patch_pusht
uv run python -m kwm.train experiment=kwm_lp_pusht
uv run tensorboard --logdir runs/                          # live curves from <run_dir>/tb/
uv run python -m kwm.plot runs/kwm_patch_pusht/<time>      # static PNG with mean +/- std bands
```

[`kwm/train.py`](../../kwm/train.py) accumulates `total_loss`, every loss/diagnostic term, and pre-clip `grad_norm` across each `train.log_every` window on-device and logs window mean (`<k>`), window std (`<k>_std`), and current `lr` to `<run_dir>/metrics.jsonl`, flushing any trailing steps at epoch end or when `train.steps` is reached. When `train.tensorboard` is enabled (`TrainSettings` in [`kwm/config/schema.py`](../../kwm/config/schema.py)), the same scalars are mirrored to `<run_dir>/tb/`.

During long epochs, `train.val_every_steps` runs mid-epoch validation (automatically saving a weights-only `<run_dir>/checkpoints/best.pt` whenever `val_total_loss` sets a new best, tracked across resume), `train.save_every_steps` atomically overwrites `<run_dir>/checkpoints/last.pt` (recording the batch offset so `train.resume` continues from the next batch in the same epoch without repeating earlier batches), and `train.keep_every_steps` writes periodic weights-only `step_N.pt` snapshots. Set any of them to `0` to disable mid-epoch triggers; epoch-end validation and checkpointing always run.

## Data

- Push-T trajectories (`pusht_noise`) with frames, actions, and agent state; see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).
- By default (`data.use_cache=false`, `model.load_encoder=true`), training decodes video frames and runs the frozen DINOv2 encoder on the fly, avoiding the large disk footprint of a full token cache. An optional 14×14 DINOv2 feature cache (`kwm/data/cache.py`, `data.use_cache=true model.load_encoder=false`) is available when disk space allows or for episode subsets (`--episodes N` + `data.n_episodes=N`).
- Actions are grouped into `frameskip`-step chunks (`5 × 2 = 10` dims on Push-T); one **K** step per chunk.

## Open questions

- Carrying detached **K** across consecutive windows of the same episode vs. fresh `_init_K` per window.
- Growing `rollout_steps` during training vs. fixed `rollout_steps`.
- Tuning `predictor.noise_scale` and `corrector.noise_scale` (including `0.0` ablations).
- Comparing `K_norm` geometries (`rmsnorm`, `layernorm`, `sphericalnorm`) now that `tau`, `gamma_var`, and `noise_scale` scale automatically with `K_coord_scale` (`kwm/models/kwm_core/norms.py`), and checking whether `l_dyn` / `l_rep` need any separate rescaling under `sphericalnorm`.
