# CLI Guide

Practical command-line recipes for training (`kwm.train`), evaluating (`kwm.eval`), visualizing single goals (`suite=viz`), and switching models, planners, modes, seeds, and runtime perf flags.

All commands run from the repository root through `uv run`. Every setting and its default lives once in its dataclass (see [configs.md](configs.md) for how Hydra composes them):

- Top-level train/eval, `perf.*`, `data.*`, and `suite.*`: [`kwm/config/schema.py`](../kwm/config/schema.py)
- `model=dino_wm` and `planner=dino_wm_cem`: [`kwm/models/dino_wm/config.py`](../kwm/models/dino_wm/config.py)
- `planner=belief_cem`: [`kwm/planning/config.py`](../kwm/planning/config.py)
- Shared K-WM filter (`kwm_core`): [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py)
- `model=kwm_patch`: [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py)

---

## 1. Anatomy of a command

Hydra overrides come in two forms:

- **Swap a config group (`group=choice`):** picks a YAML under `configs/<group>/<choice>.yaml`, e.g. `model=kwm_patch`, `planner=belief_cem`, `suite=viz`, `experiment=kwm_patch_pusht`.
- **Override a single field (`group.key=value`):** edits one field on the active dataclass, e.g. `suite.seed=7`, `planner.opt_steps=4`, `model.decoder.n_plan_patches=64`.

Misspelled keys or wrong types fail immediately at startup. To inspect the exact resolved config of **any** command without running it, append `--cfg job --resolve`:

```bash
uv run python -m kwm.eval experiment=kwm_patch_pusht planner=belief_cem suite=viz --cfg job --resolve
```

---

## 2. Switching models (`model=`, `experiment=`, `run=`)

By default (`configs/train.yaml` and `configs/eval.yaml`), the active experiment is `dino_wm_pusht` (`model=dino_wm`, `planner=dino_wm_cem`, `suite=plan`).

### Evaluate a trained run (`run=...`)

Point `run=` at any run folder written by `kwm.train`. [`load_run`](../kwm/runs.py) reads `<run>/config.yaml` and loads `<run>/checkpoints/last.pt`, so the saved run decides whether it builds `dino_wm` or `kwm_patch`:

```bash
# Trained DINO-WM run (defaults to planner=dino_wm_cem, suite=plan):
uv run python -m kwm.eval run=runs/dino_wm_pusht/<time>

# Trained K-WM-Patch run (requires planner=belief_cem):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem

# Evaluate an earlier snapshot instead of last.pt:
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> checkpoint=epoch_50.pt planner=belief_cem
```

Three useful rules when `run=` is set:

- **Encoder auto-enabled for simulator suites:** `suite=plan` and `suite=viz` encode live simulator frames, so `kwm.eval` automatically turns `model.load_encoder=true` on cache-trained runs (whose saved config had `model.load_encoder=false`) unless you explicitly pass `model.load_encoder=...`. `suite=diagnostics` keeps the saved setting so cached runs still skip loading DINOv2.
- **Output naming:** `kwm.eval` inherits `name` from the run's saved `config.yaml` (so results land at `results/<run_name>_<suite>_<time>.json`) unless you pass `name=...` explicitly.
- **Model overrides, no group swaps:** single `model.*` and `data.*` overrides (such as `model.decoder.n_plan_patches=64`) are validated against the run's saved model schema and applied on top of its config. Passing `model=kwm_patch` or `data=...` alongside `run=` raises an error because the run's `config.yaml` owns the group choice.

### Evaluate without `run=` (released checkpoint or random weights)

Without `run=`, `kwm.eval` builds whatever `model=` is active with **random weights**, unless `model.checkpoint=...` is passed (for DINO-WM's released checkpoint):

```bash
# DINO-WM released Push-T checkpoint:
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth

# Random-weight DINO-WM (smoke test):
uv run python -m kwm.eval

# Random-weight K-WM-Patch (smoke test; experiment= also sets name=kwm_patch_pusht):
uv run python -m kwm.eval experiment=kwm_patch_pusht planner=belief_cem
```

---

## 3. Switching planners and cost ablations (`planner=`)

Two planners exist under [`configs/planner/`](../configs/planner/README.md):

| Planner | Works with | What it does |
| --- | --- | --- |
| `planner=dino_wm_cem` | `dino_wm` only | Port of upstream DINO-WM's CEM and stateless MPC (`kwm/models/dino_wm/planning.py`). |
| `planner=belief_cem` | `kwm_patch`, `dino_wm`, future `kwm_lp` | Shared belief CEM and predict/correct MPC (`kwm/planning/belief_cem.py`). Uses `DinoWM.rollout_belief` (KV cache + query trim) automatically on `dino_wm`. |

```bash
# Run DINO-WM through the shared belief planner for a matched comparison:
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth planner=belief_cem

# Fast 4-iteration CEM budget ablation:
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem planner.opt_steps=4

# Vision-only planning cost (skip ProprioReadout):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem planner.alpha=0.0

# 64-patch subset planning cost ablation (kwm_patch only):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem model.decoder.n_plan_patches=64

# Combine both (64-patch, vision-only):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem planner.alpha=0.0 model.decoder.n_plan_patches=64
```

---

## 4. Switching suites (`suite=plan`, `suite=viz`, `suite=diagnostics`) and plotting

| Suite | Purpose | Key overrides |
| --- | --- | --- |
| `suite=plan` | Multi-goal Push-T benchmark (`kwm/suites/plan.py`). Writes one results JSON plus per-goal `.npz`, `.mp4`, and `.png`. | `suite.n_goals=50`, `suite.visualize=false` (skip videos/PNGs, keep `.npz`), `suite.modes=...` |
| `suite=viz` | Single-goal run saved as an executed-vs-goal `.mp4`, a start/final/goal `.png`, and an `.npz` (`kwm/suites/viz.py`). | `suite.goal_index=7`, `suite.modes=...`, `suite.fps=10`, `suite.scale=2`, `suite.hold_seconds=1.0` |
| `suite=diagnostics` | K-WM belief stability over full episodes, open-loop horizon error vs. baselines, collapse/RankMe/attention entropy, spatial patch error maps, and pooled ridge + 1-layer cross-attention pose probes (`kwm/suites/diagnostics.py`). Works directly on cached tokens without loading DINOv2. | `suite.n_episodes=...`, `suite.open_loop_horizon=...`, `suite.probe_episodes=0`, `suite.probe_attn_heads=0`, `suite.visualize=false` |

```bash
# Multi-goal eval without rendering videos (faster):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=plan suite.n_goals=10 suite.visualize=false planner=belief_cem

# Single goal video (goal_index=7 is goal 7 of suite=plan's goal set for the same suite.seed):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=viz suite.goal_index=7 planner=belief_cem

# K-WM diagnostics (writes JSON + 4 PNGs under results/):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=diagnostics

# Plot training curves from metrics.jsonl (single run or multi-run comparison) or launch TensorBoard:
uv run python -m kwm.plot runs/kwm_patch_pusht/<time>
uv run python -m kwm.plot runs/kwm_patch_pusht/<run1> runs/kwm_patch_pusht/<run2> --labels run1 run2 -o compare.png
uv run tensorboard --logdir runs/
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

# Train K-WM-Patch from videos (default — runs frozen DINOv2 on the fly, no token cache needed):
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

---

## 8. Performance and debugging flags (`perf.*`)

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
