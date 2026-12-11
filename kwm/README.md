# `kwm`

Main Python package holding the model-agnostic training and evaluation pipeline, data loaders, simulator, evaluation suites, and world model implementations. See [`docs/general_architecture.md`](../docs/general_architecture.md) for how these modules connect.

## Entry points and core modules

| File | What it does |
| --- | --- |
| [train.py](train.py) | Training CLI (`python -m kwm.train`) and model-agnostic `train(cfg)` loop (seeding, device/perf setup, dataloaders, optimization, window mean/std logging + TensorBoard, validation, checkpointing) |
| [eval.py](eval.py) | Evaluation CLI (`python -m kwm.eval`) and `evaluate(cfg)` runner; loads either a trained run (`run=...`) or a model config (e.g. `model.checkpoint=...`), dispatches to a suite, and writes results JSON |
| [plot.py](plot.py) | Training curve plotting CLI (`python -m kwm.plot <run_dir>...`) rendering grouped train mean ± std and validation curves from `metrics.jsonl` |
| [plot_rollout.py](plot_rollout.py) | Open-loop rollout comparison plotting CLI (`python -m kwm.plot_rollout <result_dir>...`) rendering the 4-panel visual-patch figure (pusher px, T-block px, T-block angle deg, visual patch MSE) and checking protocol compatibility across runs |
| [split_panels.py](split_panels.py) | Panel-splitting CLI (`python -m kwm.split_panels <result_dir>`) breaking `suite=viz` and `suite=plan` outputs into individual clean (or optionally annotated) start/goal/final PNGs and single-panel MP4s inside a fresh timestamped subfolder |
| [perf.py](perf.py) | Resolves and applies `cfg.perf` settings (precision, SDPA/FlexAttention, in-place `torch.compile`, fused AdamW, rollout batching); see [`docs/performance.md`](../docs/performance.md) |
| [registry.py](registry.py) | `build_model` and `get_suite`: a config `name` is a module name, so `model.name=dino_wm` imports `kwm/models/dino_wm/` and calls its `build(cfg)`, and `suite.name=plan` imports `kwm/suites/plan.py` and returns its `run`; `train.py` and `eval.py` never branch on component names |
| [runs.py](runs.py) | Run directory utilities: saving resolved `config.yaml`, appending `metrics.jsonl`, atomically saving/loading `checkpoints/last.pt` and `epoch_N.pt`, and `load_run()` |
| [progress.py](progress.py) | Lightweight console progress bars and timed `stage()` blocks without extra GPU syncs |
| [download.py](download.py) | Stdlib-only CLI (`python -m kwm.download`) that fetches DINO-WM's Push-T dataset and released checkpoint from OSF |

## Subpackages

| Folder | What it holds |
| --- | --- |
| [config/](config/README.md) | `torch`-free Hydra config schemas and `register_schemas()` |
| [data/](data/README.md) | Push-T normalization stats, pure-PyTorch image preprocessing, trajectory/window datasets, and offline token caching |
| [envs/](envs/README.md) | `BatchEnv` interface, `SerialBatchEnv`, and the Push-T simulator |
| [models/](models/README.md) | World model implementations (`dino_wm`, `kwm_core`, `kwm_patch`) |
| [planning/](planning/README.md) | Model-agnostic belief CEM planner and predict/correct MPC (`planner=belief_cem`) |
| [suites/](suites/README.md) | Evaluation suites (`plan`, `viz`, `diagnostics`, `rollout`), shared pose probes, and saved-episode serialization/replay |
