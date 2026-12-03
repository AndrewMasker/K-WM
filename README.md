# K-WM
Latent belief world model.

The agent's belief is a set of continuous knowledge tokens K. A prediction model P moves it forward from an action, a correction model C gives probabilities for what the observation changes, and a fold model F writes a sample from them into K.

- Architecture: [docs/general_architecture.md](docs/general_architecture.md)
- Performance: [docs/performance.md](docs/performance.md)
- Method: [docs/method_overview.md](docs/method_overview.md) (deterministic variant: [docs/det_method_overview.md](docs/det_method_overview.md))
- Subsystems: [docs/subsystems/](docs/subsystems/README.md)
- Experiments: [docs/experiments/](docs/experiments/README.md)

## Quick start

```bash
uv sync && uv run pytest
uv run python -m kwm.download   # DINO-WM's Push-T checkpoint and dataset from OSF
# DINO-WM's released Push-T checkpoint, DINO-WM's planning protocol (needs a GPU):
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth
# One goal, saved as a video:
uv run python -m kwm.eval suite=viz suite.goal_index=7 model.checkpoint=checkpoints/pusht/model_latest.pth
# Retrain DINO-WM:
uv run python -m kwm.train
# Train deterministic K-WM (training only for now; kwm.eval has no planner for it yet):
uv run python -m kwm.train experiment=kwm_det_pusht data.use_cache=true model.load_encoder=false
```

DINO-WM on Push-T is the default experiment, so the DINO-WM commands need no `experiment=`. See [docs/subsystems/dino_wm_baseline.md](docs/subsystems/dino_wm_baseline.md#running-it) for what the download fetches, training and the token cache.

## Code layout

The DINO-WM baseline and the pipeline it runs on are complete. Deterministic K-WM lives in `kwm/models/kwm_det/` and trains through the same pipeline (`experiment=kwm_det_pusht`); its planner integration is in progress; stochastic K-WM is designed in the docs with no code yet.

```
kwm/
  train.py  eval.py      entry points (python -m kwm.train / kwm.eval)
  perf.py                precision, attention backend, torch.compile, fused AdamW
  registry.py            finds a model or suite from its config name (name = module name)
  runs.py                run folders: config, metrics, checkpoints
  progress.py            console status lines
  download.py            DINO-WM's dataset and checkpoint from OSF
  config/schema.py       typed top-level settings (TrainSchema, EvalSchema, PerfSettings)
  data/                  pusht.py (normalization stats, image pipeline), datasets.py, cache.py
  envs/                  base.py (batch env), pusht.py (the simulator)
  models/dino_wm/        DINO-WM, ported from its released code: config.py (every setting and its default),
                         model.py, predictor.py, embeddings.py, encoder.py, planning.py
  models/kwm_det/        Deterministic K-WM: config.py (nested sub-configs), norms.py, blocks.py,
                         embeddings.py, encoder.py, perception.py, predictor.py, corrector.py,
                         decoder.py, model.py
  suites/                plan.py, viz.py (one goal as a video), common.py (shared helpers), episodes.py (saved episodes)
configs/                 train.yaml, eval.yaml, and groups data/ model/ planner/ suite/ experiment/
tests/                   test_dino_wm.py, test_kwm_det.py, test_pipeline.py, test_download.py, test_progress.py
```

Every setting is defined once in a dataclass (DINO-WM's in `kwm/models/dino_wm/config.py`, deterministic K-WM's in `kwm/models/kwm_det/config.py`, the top level plus data and suite groups in `kwm/config/schema.py`). Hydra checks the YAML and the command line against the dataclasses, so a misspelled key or wrong type fails at startup.
