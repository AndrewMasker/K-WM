# General Architecture

This guide explains how the repository is organized and how its pieces connect end to end. It assumes no prior familiarity with the codebase.

## 1. Big picture: what exists today

**K-WM** (Knowledge-State World Model) is a latent belief world model where an agent's belief is a set of continuous knowledge tokens **K** updated by a predict-correct filter—**P** (predict) and **C** (correct, with perception readout **R**)—and compared across two visual grounding strategies (frozen spatial patch decoding vs. learned $L_p$ distribution-matched targets) as designed in [method_overview.md](method_overview.md).

Right now, the repository has three parts:

- **Working pipeline, shared belief planner, and DINO-WM baseline (`kwm/`, `kwm/planning/`, `kwm/models/dino_wm/`):** A model-agnostic training, evaluation, data, and simulator pipeline, a shared belief-based CEM/MPC planner (`planner=belief_cem`), plus a faithful port of the **DINO-WM** baseline on **Push-T** (ported from `gaoyuezhou/dino_wm@0a9492f` so its released checkpoint loads with `strict=True` and reproduces paper numbers).
- **Shared K-WM core and grounding variants (`kwm/models/kwm_core/`, `kwm/models/kwm_patch/`, `kwm/models/kwm_lp/`):** The shared predict-correct filter and proprioception library (`KWMCoreConfig`, `ProprioReadoutConfig`, `CoreLossConfig`, idempotent K norms, transformer blocks, embeddings, frozen DINOv2 encoder, perception readout **R**, predictor **P**, corrector **C**, shared proprioception readout **D**\_prop, and `KWMBase`) plus two runnable models: `KWMPatch` (visual patch decoder **D**\_vis paired with shared **D**\_prop, `experiment=kwm_patch_pusht`) and `KWMLp` (learned-target $L_p$ visual grounding with stateless visual-only **E**, content-query readout **H**, and random-slice + axis-aligned RDMReg, sharing **D**\_prop, `experiment=kwm_lp_pusht`). Both train through the shared pipeline and evaluate through `suite=plan`, `suite=viz`, and `suite=diagnostics` with `planner=belief_cem` (`suite=rollout` covers visual-patch models).
- **Future stochastic extension (no code yet):** The stochastic extension (**Q**, **S**, **F**, KL balancing) lives in [stochastic_extension.md](stochastic_extension.md), alongside [subsystems/](subsystems/README.md) and [experiments/](experiments/README.md).

K-WM models are built to plug into this same pipeline without changing the training or evaluation runners.

---

## 2. How everything pipes together

There are two main entry points—training (`python -m kwm.train`) and evaluation (`python -m kwm.eval`)—plus two utility scripts: [`kwm/download.py`](../kwm/download.py) to fetch the Push-T dataset and DINO-WM's released checkpoint from OSF, and [`kwm/data/cache.py`](../kwm/data/cache.py) to precompute frozen encoder tokens.

### Training flow (`uv run python -m kwm.train`)

```text
configs/train.yaml + dataclass schemas + CLI overrides   (Hydra composes cfg)
  -> kwm/train.py: train(cfg)
     1. Seed RNGs, pick device/precision, create runs/<name>/<timestamp>/, write config.yaml
     2. build_model(cfg.model)         kwm/registry.py: kwm/models/<name>/build(cfg)
     3. model.configure_optimizers()   model picks its own optimizers and learning rates
     4. model.train_window()           -> (num_frames, frameskip)
     5. build_datasets(cfg.data, ...)  -> train/val PushTWindows + DataLoaders
     6. Training loop:
          batch -> model.loss(batch) -> backward -> step every optimizer
          append train/val metrics to metrics.jsonl
          atomically save checkpoints/last.pt (and periodic weights-only epoch_N.pt)
```

### Evaluation flow (`uv run python -m kwm.eval`)

```text
configs/eval.yaml + dataclass schemas + CLI overrides    (Hydra composes cfg)
  -> kwm/eval.py: evaluate(cfg)
     1. Obtain model:
          - if run=<dir> is set: kwm/runs.py:load_run() loads <run>/config.yaml
            and <run>/checkpoints/<checkpoint>, applying any CLI model.*/data.* tweaks
          - otherwise: build_model(cfg.model) (e.g. DINO-WM's released model_latest.pth)
     2. Look up the suite by name via get_suite(cfg.suite.name) ("plan" or "viz")
     3. Suite runs:
          a. Sample validation start states and action segments (same RNG order as DINO-WM)
          b. Replay those segments in PushTEnv to get start frames and goal frames
          c. Plan action sequences with CEM (open_loop) and/or receding-horizon MPC (mpc)
             using planner=dino_wm_cem or planner=belief_cem
          d. Execute plans in PushTEnv and score success and state distance
          e. Save .npz episodes (plus .mp4 video and .png summary for viz) to results/<stem>/
     4. Write results.json and resolved config.yaml to results/<stem>/
```

---

## 3. How configs work (Hydra + typed schemas)

The configuration system enforces one rule: **every setting, its type, and its default are defined once in a Python dataclass**, never duplicated in YAML files. See [configs.md](configs.md) for a step-by-step walkthrough with examples (`ConfigStore`, `_self_`, `# @package _global_`, and `--cfg`).

1. **Dataclasses are the single source of truth** (kept `torch`-free so Hydra schemas load without importing PyTorch or model code):
   - Top-level train/eval, perf, data, env, and suite schemas live in [`kwm/config/schema.py`](../kwm/config/schema.py): `TrainSchema`, `TrainSettings`, `EvalSchema`, `PerfSettings`, `TrainPerfSettings`, `EvalPerfSettings`, `PushTDataConfig`, `PushTEnvConfig`, `PlanSuiteConfig`, and `VizSuiteConfig`. See [performance.md](performance.md) for all `perf.*` runtime speedups (`kwm/perf.py`).
   - DINO-WM and its parity CEM planner schemas live in [`kwm/models/dino_wm/config.py`](../kwm/models/dino_wm/config.py): `DinoWMConfig` and `CEMConfig`.
   - Shared belief CEM planner schema lives in [`kwm/planning/config.py`](../kwm/planning/config.py): `BeliefCEMConfig`, registered as `planner/belief_cem_schema` for [`configs/planner/belief_cem.yaml`](../configs/planner/belief_cem.yaml).
   - Shared K-WM filter & proprio schemas live in [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py): `KWMCoreConfig`, `CoreLossConfig`, `PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, and `ProprioReadoutConfig`.
   - Patch-grounded K-WM schemas live in [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py): `KWMPatchConfig`, `DecoderConfig`, and `PatchLossConfig`, registered as `kwm_patch_schema` for [`configs/model/kwm_patch.yaml`](../configs/model/kwm_patch.yaml).
   - Learned-target $L_p$ K-WM schemas live in [`kwm/models/kwm_lp/config.py`](../kwm/models/kwm_lp/config.py): `KWMLpConfig`, `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, and `LpLossConfig`, registered as `kwm_lp_schema` for [`configs/model/kwm_lp.yaml`](../configs/model/kwm_lp.yaml).
2. **Schema registration:** `register_schemas()` in [`kwm/config/schema.py`](../kwm/config/schema.py) registers every dataclass into Hydra's `ConfigStore`. Both [`kwm/train.py`](../kwm/train.py) and [`kwm/eval.py`](../kwm/eval.py) call it at import time before `@hydra.main` composes the config.
3. **YAML files in [`configs/`](../configs/README.md) only compose and link groups:**
   - Entry configs ([`configs/train.yaml`](../configs/train.yaml), [`configs/eval.yaml`](../configs/eval.yaml)) pick default config groups (`data`, `model`, `planner`, `suite`, `experiment`) and Hydra output paths.
   - Each group YAML lists its registered schema first in `defaults:` (above `_self_`), so Hydra validates YAML entries and CLI overrides against the dataclass. Misspelled keys (e.g. `model.dpeth=4`) or wrong types (e.g. `train.batch_size=lots`) fail immediately at startup.
   - Cross-group references use OmegaConf `${...}` interpolations—for example, [`configs/model/dino_wm.yaml`](../configs/model/dino_wm.yaml) links `action_dim`, `frameskip`, `proprio_dim`, `n_patches`, and `visual_dim` directly to `data.*` so the model and dataset cannot disagree.
   - Experiment files under [`configs/experiment/`](../configs/experiment/README.md) use `# @package _global_` to set experiment-wide overrides (such as `name`).
4. **Overrides when evaluating a saved run:** When `run=<dir>` is passed to [`kwm/eval.py`](../kwm/eval.py), `run_overrides()` intercepts CLI `model.*` and `data.*` overrides and passes them into `load_run()` so they merge onto the run's saved `config.yaml` (swapping an entire `model=` or `data=` group with `run=` raises an error), while `perf.*` applies directly to the eval runtime.

---

## 4. Plugin architecture: names are modules, and the model contract

[`kwm/train.py`](../kwm/train.py) and [`kwm/eval.py`](../kwm/eval.py) never branch on model or suite names.

- **A name is a module ([`kwm/registry.py`](../kwm/registry.py)):** `build_model(cfg.model)` imports `kwm/models/<name>/` and calls the `build(cfg)` its `__init__.py` exports; `get_suite(name)` imports `kwm/suites/<name>.py` and returns its `run(cfg, model, device)`. There is no registration step: adding a model or suite means adding its module. Only the module asked for is imported, so importing the registry stays lightweight and a broken model cannot break the others.
- **Duck-typed model contract:** Training and checkpointing expect any model to provide:
  - `from_config(cfg)` — validate the resolved config dict against the model's dataclass and construct the model.
  - `loss(batch) -> (loss, parts)` — scalar loss for backpropagation plus a dict of named scalar loss components for logging (used for both train and validation).
  - `configure_optimizers() -> list[Optimizer]` — `train.py` zeros, backpropagates into, and steps every returned optimizer.
  - `train_window() -> (frames, frameskip)` — tells the dataset how to cut trajectory windows.
  - `trainable_state_dict()` *(optional)* — excludes frozen pretrained weights (such as DINOv2) from saved checkpoints; `load_model_state()` allows missing keys on load only if they belong to that excluded set.
  - `configure_perf(perf)` *(optional)* — receives `ResolvedPerf` from [`kwm/perf.py`](../kwm/perf.py) to switch attention kernels, toggle fused optimizers, and compile hot dynamics submodules in-place.
- **Step-by-step world-model and belief-planning interface:** `init_belief`, `predict`, `correct`, `decode`, `encode_goal`, and `goal_cost` implement the predict/correct belief loop and shared belief CEM planning described in [method_overview.md](method_overview.md) and [subsystems/planning.md](subsystems/planning.md).

---

## 5. Subsystems at a glance

### Data, preprocessing, and token caching (`kwm/data/`)
- [`kwm/data/pusht.py`](../kwm/data/pusht.py) holds `PUSHT_STATS` (DINO-WM's fixed normalization means, stds, and `action_scale`) and pure-PyTorch image transforms (`preprocess_frames`: resize short side, center-crop, map `[0, 255]` to `[-1, 1]` with mean/std `0.5`, avoiding `torchvision`).
- [`kwm/data/datasets.py`](../kwm/data/datasets.py) provides `PushTTrajectories` (loads a `train/` or `val/` split, normalizes actions and proprio, keeps raw states for evaluation, lazily reads frames via PyAV or memory-mapped `.npy` token caches) and `PushTWindows` (cuts overlapping windows of `num_frames` spaced `frameskip` env steps apart, flattening consecutive env actions into chunked model actions).
- [`kwm/data/cache.py`](../kwm/data/cache.py) precomputes frozen DINOv2 patch tokens into per-episode float16 `.npy` files so training can skip running the vision encoder (`data.use_cache=true model.load_encoder=false`).
- [`kwm/download.py`](../kwm/download.py) uses only the Python standard library to query OSF's JSON API and download/extract DINO-WM's Push-T dataset and released checkpoint.

### Shared belief planner (`kwm/planning/`)
- [`config.py`](../kwm/planning/config.py) (`BeliefCEMConfig`): `torch`-free planner settings (`planner=belief_cem`), defaulting to DINO-WM's Push-T search budget.
- [`belief_cem.py`](../kwm/planning/belief_cem.py): `Belief`, `Goal`, `BeliefModel`, and `BeliefPlanningEnv` protocols, `plan_belief_cem` (batched CEM over `model.predict` and `model.goal_cost`), and `plan_belief_mpc` (receding-horizon MPC updating the belief through `predict` + `correct` at every executed chunk).

### DINO-WM baseline (`kwm/models/dino_wm/`)
Detailed equations and design comparison live in [subsystems/dino_wm_baseline.md](subsystems/dino_wm_baseline.md); settings and defaults live in [`kwm/models/dino_wm/config.py`](../kwm/models/dino_wm/config.py).
- [`encoder.py`](../kwm/models/dino_wm/encoder.py) (`DinoV2Encoder`): frozen DINOv2 ViT-S/14 via `torch.hub`. Resizes incoming frames from `img_size` down to `(img_size // 16) * 14` before DINOv2 to match DINO-WM's patch grid, and overrides `.train()` so it always stays in eval mode.
- [`embeddings.py`](../kwm/models/dino_wm/embeddings.py) (`ProprioceptiveEmbedding`): `Conv1d` with `kernel_size=1` (a per-step linear layer whose `patch_embed` weight shape matches the released checkpoint) for action chunks and proprioception.
- [`predictor.py`](../kwm/models/dino_wm/predictor.py) (`ViTPredictor`): frame-causal Transformer over flattened `(frames * n_patches)` tokens (`[visual | proprio_emb | action_emb]`), with bidirectional attention within each frame, causal attention across frames, and optional `F.scaled_dot_product_attention`.
- [`model.py`](../kwm/models/dino_wm/model.py) (`DinoWM`): wraps encoder, embeddings, and predictor; implements teacher-forced MSE `loss`, autoregressive `rollout`, the `init_belief`/`predict`/`correct`/`decode`/`encode_goal`/`goal_cost` belief adapter, and `load_released_checkpoint` (which uses a custom unpickler with `_StandIn` shells to extract state dicts from DINO-WM's pickled modules without requiring the original repository on `sys.path`).
- [`planning.py`](../kwm/models/dino_wm/planning.py): DINO-WM's paper-parity `plan_cem` (Cross-Entropy Method in normalized action space minimizing final-frame feature MSE) and `plan_mpc` (receding-horizon MPC restarting from the latest single observation, with sticky success).

### Shared K-WM core, K-WM-Patch, and K-WM-Lp (`kwm/models/kwm_core/`, `kwm/models/kwm_patch/`, `kwm/models/kwm_lp/`)
Method details live in [method_overview.md](method_overview.md); settings and defaults live in [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py), [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py), and [`kwm/models/kwm_lp/config.py`](../kwm/models/kwm_lp/config.py).
- **Shared library (`kwm/models/kwm_core/`, no `build()`):**
  - [`norms.py`](../kwm/models/kwm_core/norms.py) (`make_K_norm`, `SphericalNorm`): idempotent, parameter-free per-token normalizations (`rmsnorm`, `layernorm`, `sphericalnorm`) applied after P and C.
  - [`blocks.py`](../kwm/models/kwm_core/blocks.py) and [`embeddings.py`](../kwm/models/kwm_core/embeddings.py): shared pre-norm `MultiHeadAttention` / `TransformerMLP` / `Transformer`, 2D sin-cos `PatchPositionEmbedding`, `VisualEmbedding`, and `Vec2TokensEmbedding`.
  - [`encoder.py`](../kwm/models/kwm_core/encoder.py) (`DinoV2Encoder`): same frozen 224 → 196 DINOv2 ViT-S/14 pipeline as DINO-WM so all models share one 14 × 14 patch cache.
  - [`perception.py`](../kwm/models/kwm_core/perception.py) (`PerceptionReadout`): embeds visual patches and proprioception to `d_obs` and cross-attends from `[K̂, x_q_glob]` to return `(z_obs, z_glob, attn)`.
  - [`predictor.py`](../kwm/models/kwm_core/predictor.py) (`Predictor`): projects chunked actions into `n_A` tokens, runs joint self-attention over `[K, A]`, and applies a zero-initialized residual + `K_norm`.
  - [`corrector.py`](../kwm/models/kwm_core/corrector.py) (`Corrector`): runs `PerceptionReadout`, pairs `[K̂, z_obs]` through `pair_proj`, mixes with `z_glob + glob_emb` via self-attention, and applies a zero-initialized residual + `K_norm`.
  - [`proprio.py`](../kwm/models/kwm_core/proprio.py) (`ProprioReadout`): shared proprioception readout head **D**\_prop—content-query cross-attention head on K predicting agent state.
  - [`base.py`](../kwm/models/kwm_core/base.py) (`KWMBase`, `KWMBelief`, `FilterRollout`): wires the shared filter and `proprio_readout` submodules, `from_config`, `configure_perf`, `read_proprio`, the `init_belief`/`predict`/`correct`/`open_loop_rollout` interface, `_run_filter_losses` (including `L_prop` and `L_roll_prop`), and the training hooks (`configure_optimizers`, `train_window`, `trainable_state_dict`).
- **Patch-grounded model (`kwm/models/kwm_patch/`):**
  - [`decoder.py`](../kwm/models/kwm_patch/decoder.py) (`Decoder`): visual patch head **D**\_vis—cross-attention trunk (no self-attention among queries) decoding visual patches (with optional 1D/2D `patch_idx` subsampling) into `visual_dim`.
  - [`model.py`](../kwm/models/kwm_patch/model.py) (`KWMPatch`, `PatchGoal`): subclasses `KWMBase`, attaches `Decoder` (**D**\_vis) alongside inherited `ProprioReadout` (**D**\_prop), exposes `decode` (`{"visual": D_vis, "proprio": D_prop}`), implements `encode_goal`/`goal_cost` (with optional `decoder.n_plan_patches` subsampling), and adds `L_pred_viz`, `t = 0`-only `L_init_rec_viz`, optional posterior `L_rec_viz`, and `L_roll_rec_viz` on top of `_run_filter_losses`.
- **Learned-target $L_p$ model (`kwm/models/kwm_lp/`):**
  - [`rdmreg.py`](../kwm/models/kwm_lp/rdmreg.py): `rep_relu` (`softplus`/`gelu` straight-through), exact `rectified_moments` / `resolve_rdmreg_params` (unit post-rectification variance scaling), on-device `sample_rdmreg_target`, deterministic `rdmreg_quantiles`, and per-timestep sliced + axis-aligned 1D 2-Wasserstein `rdmreg_loss_parts` / `rdmreg_loss`.
  - [`target_encoder.py`](../kwm/models/kwm_lp/target_encoder.py) (`TargetEncoder`, **E**): stateless visual-only encoder (own `VisualEmbedding`, learned query cross-attention pooling over visual patches, 2-layer projector MLP without dropout, optional `RepReLU`).
  - [`obs_head.py`](../kwm/models/kwm_lp/obs_head.py) (`ObsHead`, **H**): permutation-invariant content-query cross-attention readout on **K** + single `Linear` + optional `RepReLU`.
  - [`model.py`](../kwm/models/kwm_lp/model.py) (`KWMLp`, `LpGoal`): subclasses `KWMBase` (sharing `ProprioReadout`, no visual patch `decode`), adds `L_obs`, `L_roll_obs`, and `L_rdmreg` on top of `_run_filter_losses` using elementwise MSE `target_dist`, and implements `encode_goal` / `goal_cost` (`target_dist` + `alpha * MSE(D_prop(K), goal.proprio)`).

### Push-T simulator (`kwm/envs/`)
- [`kwm/envs/pusht.py`](../kwm/envs/pusht.py) (`PushTEnv`): exact PyMunk + Pygame port of DINO-WM's Push-T world (512 × 512 board, 7-D state `[agent x, agent y, T x, T y, T angle, agent vx, agent vy]`, relative PD controller, rendered RGB frames, and DINO-WM's `eval_state` success test).
- [`kwm/envs/base.py`](../kwm/envs/base.py): `BatchEnv` protocol, `SerialBatchEnv` (steps a batch of independent boards in-process and stacks results along axis 0), and `make_env()`.

### Evaluation suites, saved episodes, runs, and progress (`kwm/suites/`, `kwm/runs.py`, `kwm/progress.py`)
- [`kwm/suites/plan.py`](../kwm/suites/plan.py): `suite=plan`, running Push-T planning (`open_loop` and `mpc`) with either `planner=dino_wm_cem` or `planner=belief_cem`.
- [`kwm/suites/common.py`](../kwm/suites/common.py): the helpers both suites share, including `ReplayFromStart` (`execute` for DINO-WM's stateless MPC and `execute_steps` for belief MPC), planner dispatch (`cem_config` / `run_mode`), and the boundary unit helpers `model_obs`, `model_obs_seq`, and `denormalize_actions`.
- [`kwm/suites/viz.py`](../kwm/suites/viz.py): `suite=viz`, reusing the plan suite's goal sampling and execution for a single `goal_index` and writing side-by-side `.mp4` videos and `.png` summaries.
- [`kwm/suites/diagnostics.py`](../kwm/suites/diagnostics.py): `suite=diagnostics`, K-WM belief stability, open-loop horizon error, collapse/RankMe/attention entropy, spatial patch error maps (`kwm_patch`) or target distribution health (`kwm_lp`), and **K** pose probes.
- [`kwm/suites/rollout.py`](../kwm/suites/rollout.py) and [`kwm/plot_rollout.py`](../kwm/plot_rollout.py): `suite=rollout` and the `kwm.plot_rollout` comparison CLI, evaluating any patch-predicting world model (`DinoWM`, `KWMPatch`) in one shared DINOv2 patch space using a single frozen `PatchPoseTransformer` ([`kwm/suites/probes.py`](../kwm/suites/probes.py)).
- [`kwm/suites/episodes.py`](../kwm/suites/episodes.py): writes and loads compact `.npz` episode files (states, actions, CEM plans, env settings) and deterministically replays them in `PushTEnv`.
- [`kwm/runs.py`](../kwm/runs.py): manages `runs/<name>/<timestamp>/` (`config.yaml`, `metrics.jsonl`, atomic `checkpoints/last.pt` and `epoch_N.pt`) and `load_run()`.
- [`kwm/progress.py`](../kwm/progress.py): console progress bars and timed `stage()` context managers with zero GPU sync overhead.

---

## 6. Units at boundaries

Values cross three unit systems across disk, simulator, and model:

| Quantity | Dataset on disk | Simulator (`PushTEnv`) | Model (`DinoWM` / `CEM`) |
| --- | --- | --- | --- |
| **Visual** | `.mp4` uint8 RGB | uint8 RGB `(H, W, 3)` | float `(3, img_size, img_size)` in `[-1, 1]`, resized before DINOv2 to `(n_patches, visual_dim)` |
| **Proprio** | sliced from `states` + `velocities` (board px) | raw board px | z-scored with `PUSHT_STATS` |
| **Actions** | `rel_actions.pth`: relative px | dataset units (`px / action_scale`) | z-scored with `PUSHT_STATS`, then chunked over `frameskip` env steps |
| **State** | `states.pth` + `velocities.pth` (board px) | raw board px | never fed to the model; used only by `eval_state` |

Conversions between the simulator and model happen in `model_obs()` and `denormalize_actions()` in [`kwm/suites/common.py`](../kwm/suites/common.py).

---

## 7. Two checkpoint formats

1. **Run checkpoints (`runs/.../checkpoints/last.pt`, `epoch_N.pt`):** Plain tensor state dicts written atomically by [`kwm/runs.py`](../kwm/runs.py) and loaded safely with `weights_only=True`. `last.pt` includes optimizer states for resuming (`train.resume=...`); periodic `epoch_N.pt` snapshots store trainable weights only.
2. **DINO-WM's released checkpoint (`checkpoints/pusht/model_latest.pth`):** Pickled whole modules from the upstream repo, loaded via `load_released_checkpoint()` in [`kwm/models/dino_wm/model.py`](../kwm/models/dino_wm/model.py) (`model.checkpoint=...`).

---

## 8. Offline CPU testing (`tests/`)

All tests run on CPU with zero network access (`uv run pytest`). [`tests/conftest.py`](../tests/conftest.py) supplies `fake_pusht` (renders a tiny dataset in `pusht_noise`'s exact layout using the real `PushTEnv`) and `fake_dino` (replaces `torch.hub.load` with a tiny patch-averaging stand-in). [`tests/test_pipeline.py`](../tests/test_pipeline.py) composes real Hydra configs with tiny overrides to exercise data loading, caching, training, checkpoint resuming, and both evaluation suites end to end.
