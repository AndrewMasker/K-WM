# K-WM
Latent belief world model.

The agent's belief is a set of continuous knowledge tokens K. A prediction model P moves it forward from an action, a correction model C gives probabilities for what the observation changes, and a fold model F writes a sample from them into K.

- Method: [docs/method_overview.md](docs/method_overview.md)
- Subsystems: [docs/subsystems/](docs/subsystems/README.md)
- Experiments: [docs/experiments/](docs/experiments/)

## Code layout

```
kwm/
  registry.py     name -> (class, typed schema) registries; build(REGISTRY, cfg)
  types.py        Belief, StepNoise, Batch, LossOutput
  config/         top-level schemas and validate()
  data/           datasets (synthetic, Push-T tokens), target transform, PCA, token cache
  encoders/       frozen encoders (DINOv2 ViT-S/14, V-JEPA 2)
  models/
    base.py       WorldModel: init_belief, predict, correct, decode, loss
    kwm/          P (predictor), C and R (corrector, readout), F (folder), D (decoder)
    dino_wm/      DINO-WM baseline behind the same interface
  modules/        norms, attention blocks, Slot Attention, sampling and KL, heads
  losses/         one class per term, combined by a weighted LossSet
  planning/       CEM, MPPI, goal costs
  diagnostics/    rollout error, collapse and sample-health metrics
  suites/         eval suites: diagnostics, plan
  envs/           environments for the plan suite
  train.py  eval.py  compare.py
configs/
  data/ model/ norm/ loss/ planner/ suite/ experiment/
tests/            shape and interface tests for every component
```

Training, planning and evaluation only call the `WorldModel` interface, so K-WM, DINO-WM and any ablation are interchangeable. Every component is chosen by `name` from a config group and checked against its dataclass schema before anything is built, so a mistyped key fails at startup.

## Install

```
pip install -e ".[dev]"
pytest
```

## Train

```
python -m kwm.train experiment=kwm_pusht
python -m kwm.train experiment=kwm_pusht norm=layernorm model.n_k=256
python -m kwm.train experiment=kwm_pusht loss.terms.dyn.weight=1.0 '~loss.terms.rep'
python -m kwm.train -m experiment=kwm_pusht model.n_k=16,64,256 seed=0,1,2
python -m kwm.train experiment=debug          # tiny synthetic run, seconds on CPU
```

Each run writes `runs/<name>/<date>/` with the resolved `config.yaml`, `checkpoints/` and `metrics.jsonl`.

## Evaluate and compare

```
python -m kwm.eval run=runs/kwm_pusht/<date> suite=diagnostics
python -m kwm.eval run=runs/kwm_pusht/<date> suite=plan planner.iters=4
python -m kwm.eval experiment=dino_wm_pusht suite=plan
python -m kwm.compare results/*/*/plan.json --keys success_rate state_dist
```

With `run=`, the model and data are rebuilt from that run's saved config and checkpoint; the suite and planner come from the command. Results go to `results/<name>/<date>/<suite>.json`.

## Status

This is the skeleton: interfaces, registries, configs and tests. K-WM's P, C, F, R and D are minimal one-layer placeholders with the right inputs, outputs and set symmetries. Still stubs that raise `NotImplementedError`: the Push-T token loader and cache builder, the Push-T environment, the DINO-WM predictor port, V-JEPA 2, MPPI, and the best-of-N rollout loss `L_roll` (weight 0 by default).
