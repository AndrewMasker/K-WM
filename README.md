# K-WM
Latent belief world model.

The agent's belief is a set of continuous knowledge tokens K. A prediction model P moves it forward from an action, a correction model C gives probabilities for what the observation changes, and a fold model F writes a sample from them into K.

- Method: [docs/method_overview.md](docs/method_overview.md)
- Subsystems: [docs/subsystems/](docs/subsystems/README.md)
- Experiments: [docs/experiments/](docs/experiments/)

## Quick start

```bash
uv sync && uv run pytest
uv run python -m kwm.download   # DINO-WM's Push-T checkpoint and dataset from OSF
# DINO-WM's released Push-T checkpoint, DINO-WM's planning protocol (needs a GPU):
uv run python -m kwm.eval experiment=dino_wm_pusht suite=plan model.checkpoint=checkpoints/pusht/model_latest.pth
```

See [docs/subsystems/dino_wm_baseline.md](docs/subsystems/dino_wm_baseline.md#running-it) for what the download fetches, training and the token cache.

## Code layout

The K-WM model files are still scaffolding: each holds only a one-line docstring saying what it is for and which doc covers it. The DINO-WM baseline and the pipeline it runs on (Push-T env, dataset, cache, train, eval, run folders, registry) are implemented. The Hydra configs are complete, with defaults taken from the docs.

```
kwm/
  registry.py  types.py  components.py  runs.py  progress.py (console status lines)
  train.py  eval.py  compare.py
  config/        schema.py: typed top-level config schemas and validation
  data/          datasets.py, spec.py, targets.py, pca.py, cache.py
  encoders/      base.py: frozen encoders (DINOv2, V-JEPA 2)
  models/
    base.py      WorldModel interface: init_belief, predict, correct, decode, loss
    kwm/         model.py, predictor.py (P), corrector.py (C), readout.py (R), folder.py (F), decoder.py (D)
    dino_wm/     DINO-WM baseline behind the same interface, ported from its released code:
                 config.py (every setting and its default), model.py, predictor.py, embeddings.py, encoder.py,
                 planning.py (see docs/subsystems/dino_wm_baseline.md)
  modules/       norms.py, attention.py, slots.py, sampling.py, heads.py
  losses/        base.py, terms.py
  planning/      base.py, cem.py, mppi.py, costs.py
  diagnostics/   metrics.py
  suites/        suites.py: diagnostics and plan eval suites; viz.py: one goal as a video; episodes.py: saved episodes
  envs/          base.py
configs/         train.yaml, eval.yaml, and groups data/ model/ (with model/norm/) loss/ planner/ suite/ experiment/
tests/           one test file per area
```
