# CLI Guide

Practical command-line recipes for training (`kwm.train`), evaluating (`kwm.eval`), visualizing single goals (`suite=viz`), and switching models, planners, modes, seeds, and runtime perf flags.

All commands run from the repository root through `uv run`. Every setting and its default lives once in its dataclass (see [configs.md](configs.md) for how Hydra composes them):

- Top-level train/eval, `perf.*`, `data.*`, and `suite.*`: [`kwm/config/schema.py`](../kwm/config/schema.py)
- `model=dino_wm` and `planner=dino_wm_cem`: [`kwm/models/dino_wm/config.py`](../kwm/models/dino_wm/config.py)
- `planner=belief_cem`: [`kwm/planning/config.py`](../kwm/planning/config.py)
- Shared K-WM filter (`kwm_core`): [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py)
- `model=kwm_patch`: [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py)
- `model=kwm_lp`: [`kwm/models/kwm_lp/config.py`](../kwm/models/kwm_lp/config.py)

---

## 1. Anatomy of a command

Hydra overrides come in two forms:

- **Swap a config group (`group=choice`):** picks a YAML under `configs/<group>/<choice>.yaml`, e.g. `model=kwm_patch`, `model=kwm_lp`, `planner=belief_cem`, `suite=viz`, `experiment=kwm_patch_pusht`, `experiment=kwm_lp_pusht`.
- **Override a single field (`group.key=value`):** edits one field on the active dataclass, e.g. `suite.seed=7`, `planner.opt_steps=4`, `model.decoder.n_plan_patches=64`, `model.rdmreg.prior=gaussian`.

Misspelled keys or wrong types fail immediately at startup. To inspect the exact resolved config of **any** command without running it, append `--cfg job --resolve`:

```bash
uv run python -m kwm.eval experiment=kwm_patch_pusht planner=belief_cem suite=viz --cfg job --resolve
```

---

## 2. Switching models (`model=`, `experiment=`, `run=`)

By default (`configs/train.yaml` and `configs/eval.yaml`), the active experiment is `dino_wm_pusht` (`model=dino_wm`, `planner=dino_wm_cem`, `suite=plan`).

### Evaluate a trained run (`run=...`)

Point `run=` at any run folder written by `kwm.train`. [`load_run`](../kwm/runs.py) reads `<run>/config.yaml` and loads `<run>/checkpoints/last.pt`, so the saved run decides whether it builds `dino_wm`, `kwm_patch`, or `kwm_lp`:

```bash
# Trained DINO-WM run (defaults to planner=dino_wm_cem, suite=plan):
uv run python -m kwm.eval run=runs/dino_wm_pusht/<time>

# Trained K-WM-Patch or K-WM-Lp run (requires planner=belief_cem):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem
uv run python -m kwm.eval run=runs/kwm_lp_pusht/<time> planner=belief_cem

# Evaluate an earlier snapshot instead of last.pt:
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> checkpoint=epoch_50.pt planner=belief_cem
```

Three useful rules when `run=` is set:

- **Encoder auto-enabled for simulator suites:** `suite=plan` and `suite=viz` encode live simulator frames, so `kwm.eval` automatically turns `model.load_encoder=true` on cache-trained runs (whose saved config had `model.load_encoder=false`) unless you explicitly pass `model.load_encoder=...`. `suite=diagnostics` keeps the saved setting so cached runs still skip loading DINOv2.
- **Output naming:** `kwm.eval` inherits `name` from the run's saved `config.yaml` (so outputs land in `results/<run_name>_<suite>_<time>/` with `results.json` and the resolved `config.yaml` alongside any suite plots/videos/episodes) unless you pass `name=...` explicitly.
- **Model overrides, no group swaps:** single `model.*` and `data.*` overrides (such as `model.decoder.n_plan_patches=64`) are validated against the run's saved model schema and applied on top of its config. Passing `model=kwm_patch` or `data=...` alongside `run=` raises an error because the run's `config.yaml` owns the group choice.

### Evaluate without `run=` (released checkpoint or random weights)

Without `run=`, `kwm.eval` builds whatever `model=` is active with **random weights**, unless `model.checkpoint=...` is passed (for DINO-WM's released checkpoint):

```bash
# DINO-WM released Push-T checkpoint:
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth

# Random-weight DINO-WM (smoke test):
uv run python -m kwm.eval

# Random-weight K-WM-Patch or K-WM-Lp (smoke test):
uv run python -m kwm.eval experiment=kwm_patch_pusht planner=belief_cem
uv run python -m kwm.eval experiment=kwm_lp_pusht planner=belief_cem
```

---

## 3. Switching planners and cost ablations (`planner=`)

Two planners exist under [`configs/planner/`](../configs/planner/README.md):

| Planner | Works with | What it does |
| --- | --- | --- |
| `planner=dino_wm_cem` | `dino_wm` only | Port of upstream DINO-WM's CEM and stateless MPC (`kwm/models/dino_wm/planning.py`). |
| `planner=belief_cem` | `kwm_patch`, `kwm_lp`, `dino_wm` | Shared belief CEM and predict/correct MPC (`kwm/planning/belief_cem.py`). Uses `DinoWM.rollout_belief` (KV cache + query trim) automatically on `dino_wm`. On `kwm_patch` and `kwm_lp`, `planner.alpha` weights the shared **D**\_prop proprio cost against the visual cost (any value >= 0; `0.0` skips **D**\_prop). |

```bash
# Run DINO-WM through the shared belief planner for a matched comparison:
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth planner=belief_cem

# Fast 4-iteration CEM budget ablation:
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem planner.opt_steps=4

# Vision-only planning cost (skip ProprioReadout; works for kwm_patch and kwm_lp):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem planner.alpha=0.0

# 64-patch subset planning cost ablation (kwm_patch only):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem model.decoder.n_plan_patches=64

# Combine both (64-patch, vision-only):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem planner.alpha=0.0 model.decoder.n_plan_patches=64
```

---

## 4. Switching suites (`suite=plan`, `suite=viz`, `suite=diagnostics`, `suite=rollout`) and plotting

| Suite | Purpose | Key overrides |
| --- | --- | --- |
| `suite=plan` | Multi-goal Push-T benchmark (`kwm/suites/plan.py`). Writes one results JSON plus per-goal `.npz`, `.mp4`, and `.png`. | `suite.n_goals=50`, `suite.visualize=false` (skip videos/PNGs, keep `.npz`), `suite.modes=...` |
| `suite=viz` | Single-goal run saved as an executed-vs-goal `.mp4`, a start/final/goal `.png`, and an `.npz` (`kwm/suites/viz.py`). | `suite.goal_index=7`, `suite.modes=...`, `suite.fps=10`, `suite.scale=2`, `suite.hold_seconds=1.0` |
| `suite=diagnostics` | K-WM belief stability over full episodes, open-loop horizon error vs. baselines, collapse/RankMe/attention entropy, spatial patch error maps, and pooled ridge + 1-layer cross-attention pose probes (`kwm/suites/diagnostics.py`). Works directly on cached tokens without loading DINOv2. | `suite.n_episodes=...`, `suite.open_loop_horizon=...`, `suite.probe_episodes=0`, `suite.probe_attn_heads=0`, `suite.visualize=false` |
| `suite=rollout` | Model-agnostic open-loop visual-patch rollout evaluation across `DinoWM` and `KWMPatch` (`kwm/suites/rollout.py`). Evaluates pusher px, T-block px, T-block angle deg, and visual patch MSE over `h = 0..H` using one shared frozen `PatchPoseTransformer` trained on real DINOv2 patches (`kwm/suites/probes.py`). | `suite.viz_target_layernorm=...`, `suite.context_mode=closed_loop\|single_frame`, `suite.open_loop_horizon=...`, `suite.n_episodes=...`, `suite.probe_episodes=...`, `suite.probe_dim=...`, `suite.probe_depth=...`, `suite.visualize=false` |

```bash
# Multi-goal eval without rendering videos (faster):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=plan suite.n_goals=10 suite.visualize=false planner=belief_cem

# Single goal video (goal_index=7 is goal 7 of suite=plan's goal set for the same suite.seed):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=viz suite.goal_index=7 planner=belief_cem

# K-WM diagnostics (writes JSON + 4 PNGs under results/):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=diagnostics

# Model-agnostic open-loop visual-patch rollout comparison (DINO-WM vs. K-WM-Patch):
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth suite=rollout name=dino_wm
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=rollout name=kwm_patch
uv run python -m kwm.plot_rollout results/dino_wm_rollout_<time> results/kwm_patch_rollout_<time> \
    --labels "DINO-WM" "K-WM-Patch" -o rollout_comparison.png

# Plot training curves from metrics.jsonl (single run or multi-run comparison) or launch TensorBoard:
uv run python -m kwm.plot runs/kwm_patch_pusht/<time>
uv run python -m kwm.plot runs/kwm_patch_pusht/<run1> runs/kwm_patch_pusht/<run2> --labels run1 run2 -o compare.png
uv run tensorboard --logdir runs/

# Break a viz or plan results folder into individual clean panels (writes to <results_dir>/panels_<time>/):
uv run python -m kwm.split_panels results/dino_wm_pusht_viz_<time>
# Export specific goals at 512 px, overlay live --state-dist and/or final --outcome on videos, or add headers/labels:
uv run python -m kwm.split_panels results/dino_wm_pusht_plan_<time> --goals 7 42 --render-size 512
uv run python -m kwm.split_panels results/dino_wm_pusht_viz_<time> --state-dist --outcome
uv run python -m kwm.split_panels results/dino_wm_pusht_viz_<time> --headers --labels
```

---

## 5. Toggling `open_loop` and `mpc` (`suite.modes`, MPC controls)

Pass a list to `suite.modes` (quote the brackets in bash/zsh so the shell does not expand them):

```bash
# Open-loop only (one CEM plan of planner.horizon chunks, executed in full):
uv run python -m kwm.eval ... suite.modes='[open_loop]'

# MPC only:
uv run python -m kwm.eval ... suite.modes='[mpc]'

# Both modes on the same goals (e.g. in suite=viz, which runs open_loop alone by default):
uv run python -m kwm.eval suite=viz ... suite.modes='[open_loop,mpc]'
```

Common MPC overrides (shared by `plan` and `viz`):

```bash
# Receding-horizon replanning after every 1 model chunk (5 env steps) instead of all 5 chunks:
uv run python -m kwm.eval ... suite.modes='[mpc]' suite.chunks_per_replan=1 suite.max_replans=10

# Uncapped MPC + simulator early stop (reproducing upstream DINO-WM's published protocol):
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth suite.max_replans=null suite.sim_early_stop=true
```

---

## 6. Changing seeds and reproducibility

- **`suite.seed`** controls goal sampling, per-episode simulator seeds, `K_0` initialization (`init_belief`), `n_plan_patches` subsampling (`encode_goal`), and CEM candidate sampling in both `suite=plan` and `suite=viz`.
  - Under `planner=belief_cem`, each goal index `i` gets its own BLAKE2b-derived generator streams (`init_belief`, `encode_goal`, `cem`) and each mode (`open_loop`, `mpc`) starts from fresh generators, so `suite=viz suite.goal_index=i` matches goal `i` inside `suite=plan` and `suite.modes='[mpc]'` matches the `mpc` half of `suite.modes='[open_loop,mpc]'`.
- **`suite.goal_index`** (`suite=viz` only) picks which goal (`0`, `1`, `2`, ...) from that `suite.seed`'s sampled list to run.
- **`seed`** (top-level) seeds training (`kwm.train`): weight initialization, a dedicated training `DataLoader` shuffle generator + worker seeds, and a `fork_rng`-isolated validation seed (so validation is repeatable across epochs and never alters the training RNG stream), and which validation windows are scored: `fixed_val_subset` (`kwm/train.py`) shuffles the val windows once with a seeded generator and keeps the first `train.val_batches` batches, so every epoch and every resume scores the same windows, spread across episodes.

```bash
# Same goal set (default seed), pick a different goal in viz:
uv run python -m kwm.eval suite=viz suite.goal_index=12 model.checkpoint=checkpoints/pusht/model_latest.pth

# Sample a completely different goal set and CEM noise stream:
uv run python -m kwm.eval suite=viz suite.seed=7 model.checkpoint=checkpoints/pusht/model_latest.pth
```

---

## 7. Training commands (`kwm.train`)

```bash
# Train DINO-WM from videos (default):
uv run python -m kwm.train

# Train K-WM-Patch from videos (runs frozen DINOv2 on the fly, no token cache needed):
uv run python -m kwm.train experiment=kwm_patch_pusht

# Quick smoke test (10 optimizer steps, writing to a temporary run directory):
uv run python -m kwm.train experiment=kwm_patch_pusht train.steps=10 hydra.run.dir=/tmp/kwm_smoke

# Resume training from a saved checkpoint (works mid-epoch too: skips already-trained batches):
uv run python -m kwm.train experiment=kwm_patch_pusht train.resume=runs/kwm_patch_pusht/<time>/checkpoints/last.pt

# Control mid-epoch checkpointing (atomically overwrites last.pt) and mid-epoch validation (0 disables):
uv run python -m kwm.train experiment=kwm_patch_pusht train.save_every_steps=500 train.val_every_steps=500

# Override K-WM architecture or loss settings:
uv run python -m kwm.train experiment=kwm_patch_pusht model.n_K=64 model.K_norm=layernorm model.loss.l_prop=0.0 model.loss.l_roll_prop=0.0

# Optional: build a frozen DINOv2 token cache (full 18,500 episodes needs ~550 GB; use --episodes N for subsets):
uv run python -m kwm.data.cache --root data/pusht_noise --out data/cache/pusht_dinowm_196 --episodes 500
# After a partial build (--episodes N), pass data.n_episodes=N alongside data.use_cache=true:
uv run python -m kwm.train experiment=kwm_patch_pusht data.use_cache=true data.n_episodes=500 model.load_encoder=false
```

### Targeting optimizer steps vs. epochs (`train.steps`)

[`PushTWindows`](../kwm/data/datasets.py) slices every overlapping window (`T - num_frames * frameskip + 1` per episode), so models with different window lengths have different numbers of steps per epoch on `pusht_noise`. Passing `train.steps=150000` instead of tuning `train.epochs`:

- Gives `dino_wm` and `kwm_patch` the **exact same** number of optimizer updates.
- Aligns cosine learning-rate decay (`lr_schedule="cosine"` in [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py)) so the LR finishes decaying right at the step budget.
- Stops cleanly mid-epoch (flushing metrics, running final validation, and saving `checkpoints/last.pt`).

`kwm.train` prints the exact `steps/epoch` in its `[train] data:` startup line, or you can inspect your local dataset directly:

```bash
uv run python -c "import pickle; ls=pickle.load(open('data/pusht_noise/train/seq_lengths.pkl','rb')); print('kwm_patch:', sum(max(t-54,0) for t in ls)//32, 'steps/ep | dino_wm:', sum(max(t-19,0) for t in ls)//32, 'steps/ep')"
```

### Checkpoints and disk usage

- **Run folders never overwrite each other:** every launch creates a new `runs/<name>/<YYYYMMDD_HHMMSS>/` directory.
- **`checkpoints/last.pt` overwrites atomically:** written every `train.save_every_steps` steps and at each epoch / run exit. It holds trainable weights, optimizer states, the mid-epoch resume cursor, and `best_val_loss`.
- **`checkpoints/best.pt` keeps your lowest validation loss:** updated atomically (weights-only) whenever a validation check beats the lowest `val_total_loss` seen so far (preserved across `train.resume`), so late instability or a crash never loses your best weights. Evaluate it with `checkpoint=best.pt`.
- **`checkpoints/step_N.pt` snapshots accumulate periodically:** written as weights-only files every `train.keep_every_steps` steps (`train.keep_every_steps=0` disables them), giving you clean checkpoints along long mid-epoch runs without storing optimizer states.
- **`checkpoints/epoch_N.pt` snapshots accumulate per epoch:** written as weights-only files every `train.save_every` completed epochs (and on the final epoch of an epoch-budgeted run). Pass `train.save_every=0` to disable them, or `train.save_every=1` to also snapshot every completed epoch.

### Managing GPU memory (12 GB desktop GPUs and smaller)

In `kwm_patch`, Stage 2 open-loop overshooting (`KWMBase._run_filter_losses` + `KWMPatch.decode_random_patches`) dominates activation VRAM because every chunk rolls `P` and decodes random visual patches inside the same autograd graph as Stage 1. On a 12 GB desktop GPU (such as an RTX 3060), pair `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` with one of:

- **Keep `train.batch_size=32`, stride Stage 2 chunks:** add `model.loss.rollout_stride=2` (cuts Stage 2 open-loop chunks in half and speeds up training) or `model.loss.rollout_stride=5` (tiles non-overlapping chunks across the window).
- **Keep `model.loss.rollout_stride=1`, halve batch size:** add `train.batch_size=16` (cuts activation memory roughly in half).
- **Tighter VRAM (e.g. 6–8 GB GPUs):** combine both (`train.batch_size=16 model.loss.rollout_stride=2`).

### Optional training tweaks

Check [`TrainSettings`](../kwm/config/schema.py) for all loop defaults; common overrides for long raw-video runs:

- **DataLoader workers vs. host RAM:** the default `train.num_workers` keeps spawned-worker host RAM comfortable on 16 GB desktops (with `prefetch_factor=1` on train and main-process validation so validation never adds a RAM hump). Only bump to `train.num_workers=8` if `nvidia-smi` shows low GPU utilization *and* you have ample host RAM (32 GB+).
- **Step and epoch snapshots:** adjust `train.keep_every_steps=10000` (or `25000` for fewer files, `0` to disable) and `train.save_every=1` to control how many intermediate `step_N.pt` / `epoch_N.pt` files are kept alongside `best.pt` and `last.pt`.
- **Validation frequency:** raise `train.val_every_steps=2500` or `5000` to spend less wall time on periodic validation (keeping fewer, coarser validation points), or keep it smaller for denser curves and more frequent `best.pt` checks.
- **Live monitoring:** watch `train/*` and `val/*` curves in real time with `uv run tensorboard --logdir runs/`, or render a summary PNG at any time with `uv run python -m kwm.plot runs/<name>/<time>`.
- **Resuming after an interruption:** pass `train.resume=runs/<name>/<time>/checkpoints/last.pt` alongside the same `experiment=`, `seed=`, `train.steps=`, and memory flags (`model.loss.rollout_stride=...` / `train.batch_size=...`). Add `hydra.run.dir=runs/<name>/<time>` if you want TensorBoard and `metrics.jsonl` to append into the same run folder.
- **Resuming with the same loss:** `train.resume` restores weights, optimizer states and `best_val_loss`, but loss settings come from the current defaults and command line, not from the old run's `config.yaml`. If they differ, the run continues on a different objective and `best.pt` compares losses that are not on the same scale — pass the same `model.loss.*` overrides you launched the run with (e.g., older posterior-only `kwm_patch` runs need `model.loss.l_rec_viz=1.0 model.loss.l_pred_viz=0.0 model.loss.l_init_rec_viz=0.0 model.loss.detach_rollout_start=true model.loss.l_rep=0.1`).

---

## 8. End-to-end train, diagnose, evaluate, and compare workflow

A complete Push-T comparison loop for `kwm_patch` vs. `dino_wm` on raw videos (no token cache required):

### Step 1 — Pre-flight smoke test (verify VRAM, throughput, and GPU utilization)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python -m kwm.train \
  experiment=kwm_patch_pusht seed=0 name=smoke_kwm \
  train.steps=100 train.val_every_steps=50 train.save_every_steps=50 \
  model.loss.rollout_stride=2
```

Expect a brief pause on step 1 for `torch.compile` warmup (and the first-time DINOv2 download); read steady-state `step/s` and `eta` from step 50 onward. If you prefer `model.loss.rollout_stride=1`, swap `model.loss.rollout_stride=2` for `train.batch_size=16`. Remove `runs/smoke_kwm` once verified.

### Step 2 — Train K-WM-Patch and DINO-WM (matched step budget)

```bash
# K-WM-Patch (12 GB GPU memory-manageable command + optional tweaks):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python -m kwm.train \
  experiment=kwm_patch_pusht seed=0 train.steps=150000 \
  model.loss.rollout_stride=2 \
  train.save_every=1 train.val_every_steps=2500

# DINO-WM baseline trained from scratch for the same 150k steps (or skip and evaluate checkpoints/pusht/model_latest.pth):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python -m kwm.train \
  experiment=dino_wm_pusht seed=0 train.steps=150000 \
  train.save_every=1 train.val_every_steps=2500
```

*(If you want `model.loss.rollout_stride=1` on `kwm_patch`, replace `model.loss.rollout_stride=2` with `train.batch_size=16`. To evaluate the best validation checkpoint instead of `last.pt` in Steps 4–6, pass `checkpoint=best.pt`.)*

### Step 3 — Inspect training curves

```bash
uv run python -m kwm.plot runs/kwm_patch_pusht/<kwm_time>
uv run python -m kwm.plot runs/dino_wm_pusht/<dino_time>
uv run tensorboard --logdir runs/
```

### Step 4 — Run K-WM diagnostics (`suite=diagnostics`)

Checks closed-loop belief stability, open-loop horizon error vs. persistence/step-0 baselines, RankMe / collapse metrics, spatial patch error maps, and pooled ridge + 1-layer cross-attention pose probes (`suite=diagnostics` is K-WM-only):

```bash
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<kwm_time> suite=diagnostics
```

### Step 5 — Run matched planning benchmarks (`suite=plan`)

Evaluate both models through the shared belief planner (`planner=belief_cem`) on the exact same goal set (`suite.seed`), and optionally run DINO-WM through its ported planner (`planner=dino_wm_cem`) for paper-parity checks:

```bash
# K-WM-Patch (shared belief planner):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<kwm_time> suite=plan planner=belief_cem

# Trained DINO-WM (matched shared belief planner):
uv run python -m kwm.eval run=runs/dino_wm_pusht/<dino_time> suite=plan planner=belief_cem

# Released DINO-WM checkpoint (matched shared belief planner, or omit planner= for dino_wm_cem):
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth suite=plan planner=belief_cem
```

Add `suite.visualize=false` to skip per-goal `.mp4`/`.png` rendering during large sweeps (`.npz` episodes and the summary JSON are still saved).

### Step 6 — Inspect qualitative rollouts and compare JSON results

```bash
# Side-by-side summary table from every saved plan results.json under results/:
uv run python -c 'import glob, json
for p in sorted(glob.glob("results/*_plan_*/results.json")):
    d = json.load(open(p))
    ol, mpc = d.get("open_loop", {}), d.get("mpc", {})
    nan = float("nan")
    os_, od = ol.get("success_rate", nan), ol.get("mean_state_dist", nan)
    ms, md = mpc.get("success_rate", nan), mpc.get("mean_state_dist", nan)
    print(f"{p}: OL succ={os_:.2%} dist={od:.1f} | MPC succ={ms:.2%} dist={md:.1f}")'

# Watch the same goal side by side across both models:
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<kwm_time> suite=viz suite.goal_index=7 suite.modes='[open_loop,mpc]' planner=belief_cem
uv run python -m kwm.eval run=runs/dino_wm_pusht/<dino_time> suite=viz suite.goal_index=7 suite.modes='[open_loop,mpc]' planner=belief_cem
```

---

## 9. Performance and debugging flags (`perf.*`)

See [performance.md](performance.md) for how each flag works. Common eval overrides:

```bash
# K-WM-Patch has tiny 34-token predictor sequences, so larger rollout batches saturate GPUs on multi-goal evals:
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem perf.rollout_batch_size=1500

# Quick single-goal viz without waiting for torch.compile warmup:
uv run python -m kwm.eval suite=viz suite.goal_index=7 model.checkpoint=checkpoints/pusht/model_latest.pth perf.compile=off

# Exact fp32 reference path (for debugging or strict numeric comparisons):
uv run python -m kwm.eval ... perf.precision=fp32 perf.attention=explicit perf.compile=off perf.kv_cache=false perf.batch_goals=false

# Force CPU execution (e.g. quick sanity check without a GPU):
uv run python -m kwm.eval suite=viz experiment=kwm_patch_pusht planner=belief_cem planner.num_samples=8 planner.topk=2 planner.opt_steps=2 device=cpu
```
