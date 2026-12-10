# `kwm/suites`

Evaluation suites, plus compact episode saving and deterministic replay. Each suite is a module named after its `suite.name` that defines `run(cfg, model, device) -> dict`; [`kwm/registry.py`](../registry.py) finds it and [`kwm/eval.py`](../eval.py) calls it.

## Contents

| File | What it holds |
| --- | --- |
| [plan.py](plan.py) | `suite=plan`: runs Push-T validation goal planning (`dino_wm_cem` or `belief_cem`) in `open_loop` and `mpc` modes, and writes an `.npz` episode plus `viz.py`'s `.mp4` and `.png` for every goal and mode |
| [viz.py](viz.py) | `suite=viz`, which runs a single `goal_index` matching the `plan` suite (`dino_wm_cem` or `belief_cem`) and writes a side-by-side `.mp4` video, a start/final/goal `.png` summary, and an `.npz` episode; its `write_goal_media` writes one goal's video and summary for both suites |
| [diagnostics.py](diagnostics.py) | `suite=diagnostics`: K-WM diagnostic suite measuring long-horizon closed-loop stability, open-loop error vs. horizon (against persistence and mean baselines), collapse/RankMe/attention-entropy signals, spatial patch error maps, and closed-form linear / cross-attention pose probes on **K** |
| [rollout.py](rollout.py) | `suite=rollout`: model-agnostic open-loop visual-patch rollout suite comparing any patch-predicting world model (`DinoWM`, `KWMPatch`) in one shared DINOv2 patch space (LayerNorm or raw) with one frozen `PatchPoseTransformer` for pusher px, T-block px, T-block angle deg, and visual patch MSE across `h = 0..H` |
| [probes.py](probes.py) | Shared pose-probe primitives (`RidgeModel`, `fit_ridge`, `PatchPoseTransformer`, `fit_patch_pose_transformer`), pose scoring, visual-target space validation (`resolve_model_visual_space`), and trajectory/start helpers used by `diagnostics.py` and `rollout.py` |
| [common.py](common.py) | Helpers both suites share (not a suite itself): `sample_goal_segments`, `setup_goals`, `run_mode`, `cem_config`, `ReplayFromStart` (`execute` and `execute_steps`), `PlanReporter`, `save_episodes`, result summary helpers (`summarize_state_errors`, `summarize_actions`, `summarize_cem_cost`, `summarize_plan_timing`), and the unit converters `model_obs`, `model_obs_seq`, and `denormalize_actions` |
| [episodes.py](episodes.py) | `save_episode`, `load_episode`, `env_settings`, and `replay()` for storing compact `.npz` episodes (states, actions, CEM plans, env settings) and deterministically re-rendering them in `PushTEnv` |
| [`__init__.py`](__init__.py) | Package marker |
