# `kwm/suites`

Evaluation suites registered via `@register_suite` and invoked by [`kwm/eval.py`](../eval.py), plus compact episode saving and deterministic replay.

## Contents

| File | What it holds |
| --- | --- |
| [suites.py](suites.py) | Registers `suite=plan` (`plan_suite`, reproducing DINO-WM's Push-T validation goal protocol in `open_loop` and `mpc` modes, and writing an `.npz` episode plus `viz.py`'s `.mp4` and `.png` for every goal and mode); also provides shared helpers `sample_goal_segments`, `setup_goals`, `run_mode`, `ReplayFromStart`, `PlanReporter`, `save_episodes`, and unit converters `model_obs` and `denormalize_actions` |
| [viz.py](viz.py) | Registers `suite=viz` (`viz_suite`), which runs a single `goal_index` matching the `plan` suite and writes a side-by-side `.mp4` video, a start/final/goal `.png` summary, and an `.npz` episode; its `write_goal_media` writes one goal's video and summary for both suites |
| [episodes.py](episodes.py) | `save_episode`, `load_episode`, `env_settings`, and `replay()` for storing compact `.npz` episodes (states, actions, CEM plans, env settings) and deterministically re-rendering them in `PushTEnv` |
| [`__init__.py`](__init__.py) | Package marker |
