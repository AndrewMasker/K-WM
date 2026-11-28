# K-WM
Latent belief world model.

The agent's belief is a set of continuous knowledge tokens K. A prediction model P moves it forward from an action, a correction model C gives probabilities for what the observation changes, and a fold model F writes a sample from them into K.

- Method: [docs/method_overview.md](docs/method_overview.md)
- Subsystems: [docs/subsystems/](docs/subsystems/README.md)
- Experiments: [docs/experiments/](docs/experiments/)

## Code layout

This is scaffolding. Each Python file holds only a one-line docstring saying what it is for and which doc covers it; the code is still to be written. The Hydra configs are complete, with defaults taken from the docs.

```
kwm/
  registry.py  types.py  components.py  runs.py
  train.py  eval.py  compare.py
  config/        schema.py: typed top-level config schemas and validation
  data/          datasets.py, spec.py, targets.py, pca.py, cache.py
  encoders/      base.py: frozen encoders (DINOv2, V-JEPA 2)
  models/
    base.py      WorldModel interface: init_belief, predict, correct, decode, loss
    kwm/         model.py, predictor.py (P), corrector.py (C), readout.py (R), folder.py (F), decoder.py (D)
    dino_wm/     DINO-WM baseline behind the same interface, ported from its released code:
                 model.py, predictor.py, embeddings.py, encoder.py, planning.py (see docs/subsystems/dino_wm_baseline.md)
  modules/       norms.py, attention.py, slots.py, sampling.py, heads.py
  losses/        base.py, terms.py
  planning/      base.py, cem.py, mppi.py, costs.py
  diagnostics/   metrics.py
  suites/        suites.py: diagnostics and plan eval suites
  envs/          base.py
configs/         train.yaml, eval.yaml, and groups data/ model/ norm/ loss/ planner/ suite/ experiment/
tests/           one test file per area
```
