# How Configs Work

This guide explains how Hydra, OmegaConf, and Python dataclasses work together in this repository to build the config object (`cfg`) passed to training and evaluation.

The central rule is **single source of truth**: every setting, its type, and its default value are defined once in a Python dataclass—never duplicated in YAML files.

- Top-level, data, env, and suite dataclasses: [`kwm/config/schema.py`](../kwm/config/schema.py)
- DINO-WM model and parity CEM planner dataclasses: [`kwm/models/dino_wm/config.py`](../kwm/models/dino_wm/config.py)
- Shared belief CEM planner dataclass (`BeliefCEMConfig`, registered as `planner/belief_cem_schema`): [`kwm/planning/config.py`](../kwm/planning/config.py)
- Shared K-WM filter & proprio dataclasses (`KWMCoreConfig`, `CoreLossConfig`, `PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, `ProprioReadoutConfig`): [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py)
- Patch-grounded K-WM dataclasses (`KWMPatchConfig`, `DecoderConfig`, `PatchLossConfig`; registered as `kwm_patch_schema`): [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py)
- Learned-target $L_p$ K-WM dataclasses (`KWMLpConfig`, `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, `LpLossConfig`; registered as `kwm_lp_schema`): [`kwm/models/kwm_lp/config.py`](../kwm/models/kwm_lp/config.py)
- YAML entry points and config groups: [`configs/`](../configs/README.md)

---

## 1. How `- train_schema` connects to `TrainSchema`

When you open [`configs/train.yaml`](../configs/train.yaml), the first line under `defaults:` is `- train_schema`, even though there is no `configs/train_schema.yaml` file on disk. Hydra finds it through its built-in **`ConfigStore`**.

1. **Registration runs at import time.** Near the top of [`kwm/train.py`](../kwm/train.py) (and [`kwm/eval.py`](../kwm/eval.py)), before `main()` is called, Python runs `register_schemas()`.
2. **`ConfigStore` acts like a virtual config folder in memory.** Inside `register_schemas()` ([`kwm/config/schema.py`](../kwm/config/schema.py)), every dataclass is stored under a string name:

   ```python
   cs = ConfigStore.instance()
   cs.store(name="train_schema", node=TrainSchema)
   cs.store(group="data", name="pusht_dinowm_schema", node=PushTDataConfig)
   cs.store(group="model", name="dino_wm_schema", node=DinoWMConfig)
   ...
   ```

   - `name="train_schema"` acts like a virtual file `configs/train_schema.yaml`.
   - `group="model", name="dino_wm_schema"` acts like a virtual file `configs/model/dino_wm_schema.yaml`.
3. **Hydra turns the dataclass into a typed structured config.** When `@hydra.main` composes `configs/train.yaml` and sees `- train_schema`, it looks in `configs/` on disk and in `ConfigStore`, finds `TrainSchema`, and builds an OmegaConf structured config with all of its fields, defaults, and type annotations (`int`, `bool`, `Optional[int]`, etc.).

Because every YAML starts from its schema dataclass, any typo (`model.dpeth=4`) or wrong type (`train.batch_size=lots`) fails immediately at startup instead of being silently ignored. The schema files also stay `torch`-free so configs load and validate without importing PyTorch or model code.

---

## 2. Step-by-step: how `defaults:` merges into one `cfg`

When you run `uv run python -m kwm.train`, Hydra reads [`configs/train.yaml`](../configs/train.yaml):

```yaml
defaults:
  - train_schema
  - data: pusht_dinowm
  - model: dino_wm
  - _self_
  - experiment: dino_wm_pusht
```

Hydra builds **one nested dictionary** by merging these entries from top to bottom—**later items override earlier items**:

1. **`train_schema`** — starts with the top-level fields of `TrainSchema` (`name`, `seed`, `data`, `model`, `train`, `perf`) and their defaults from `kwm/config/schema.py`.
2. **`data: pusht_dinowm`** — loads [`configs/data/pusht_dinowm.yaml`](../configs/data/pusht_dinowm.yaml), which starts from `pusht_dinowm_schema` (`PushTDataConfig`), and places the result under `cfg.data`.
3. **`model: dino_wm`** — loads [`configs/model/dino_wm.yaml`](../configs/model/dino_wm.yaml), which starts from `dino_wm_schema` (`DinoWMConfig`), adds `${data.*}` links (e.g. `frameskip: ${data.action_chunk}`), and places the result under `cfg.model`.
4. **`_self_`** — applies the body of `configs/train.yaml` itself (its `hydra:` block).
5. **`experiment: dino_wm_pusht`** — loads [`configs/experiment/dino_wm_pusht.yaml`](../configs/experiment/dino_wm_pusht.yaml) and merges it into the root of `cfg` (see below).
6. **Command-line overrides** — anything you pass on the CLI (e.g. `perf.precision=fp32`) is merged last and wins over everything in `defaults:`.

---

## 3. What `_self_` does

A Hydra YAML file has two parts: its `defaults:` list (other configs it pulls in) and its **own body** (the keys written directly in that file outside `defaults:`).

**`_self_` marks where in the merge order to apply that file's own body.** Its position determines who wins if two files define the same key.

### Example 1: a group YAML overriding its schema

In [`configs/model/dino_wm.yaml`](../configs/model/dino_wm.yaml):

```yaml
defaults:
  - dino_wm_schema   # 1st: load defaults from DinoWMConfig
  - _self_           # 2nd: apply the lines below in this file

frameskip: ${data.action_chunk}
```

Because `_self_` comes **after** `dino_wm_schema`, `frameskip: ${data.action_chunk}` overrides the static default from `DinoWMConfig` so the model automatically tracks whatever `data.action_chunk` is set to. If `_self_` were listed first, `dino_wm_schema` would overwrite the interpolation back to its static default.

### Example 2: letting `experiment:` override the main config

In [`configs/train.yaml`](../configs/train.yaml) and [`configs/eval.yaml`](../configs/eval.yaml):

```yaml
defaults:
  - train_schema
  - data: pusht_dinowm
  - model: dino_wm
  - _self_                    # apply train.yaml's body here
  - experiment: dino_wm_pusht # applied LAST, so the experiment wins
```

Putting `_self_` **above** `experiment:` ensures that any experiment preset gets the final word over keys in `train.yaml` / `eval.yaml` (including `hydra:` settings).

---

## 4. What `experiment/` and `# @package _global_` do

[`configs/experiment/dino_wm_pusht.yaml`](../configs/experiment/dino_wm_pusht.yaml) is intentionally minimal:

```yaml
# @package _global_
name: dino_wm_pusht
```

Two things often surprise newcomers here:

1. **`name: dino_wm_pusht` does not select the model or dataset.** It is just a label string used to name the output folder (`runs/dino_wm_pusht/<timestamp>/`) and eval results folder (`results/dino_wm_pusht_plan_<timestamp>/results.json`). The file is tiny because `train.yaml` and `eval.yaml` already pick `data: pusht_dinowm` and `model: dino_wm`, and every dataclass default already matches DINO-WM's Push-T settings.
2. **`# @package _global_` targets the root of `cfg`.** Normally, a file inside `configs/experiment/` would be nested under `cfg.experiment`. The `# @package _global_` header tells Hydra to merge its keys into the **top level** of `cfg` instead—so `name: dino_wm_pusht` overwrites `cfg.name`.

An experiment file is a **reusable preset**: a named set of overrides you can select with one flag (`experiment=...`) instead of typing them on every command line. It can swap whole groups, set any key in the composed config, and name the run. `dino_wm_pusht` needs none of that because DINO-WM is already the default everywhere, so it only sets the name. [`configs/experiment/kwm_patch_pusht.yaml`](../configs/experiment/kwm_patch_pusht.yaml) does the most important one, swapping the model group:

```yaml
# @package _global_
defaults:
  - override /model: kwm_patch
name: kwm_patch_pusht
```

Running `uv run python -m kwm.train experiment=kwm_patch_pusht` swaps the model group to `kwm_patch` and names the run folder `runs/kwm_patch_pusht/<timestamp>/`, without editing `configs/train.yaml`. `override /model` is needed because `train.yaml` already picks `model: dino_wm`; without the `defaults:` entry the preset would only rename a DINO-WM run.

What a preset is for, beyond the model swap:
- **Reproducible comparisons.** A run's whole configuration is one name, saved with the run (`config.yaml`), instead of a long command line that has to be retyped exactly.
- **Separate run folders and results files per experiment,** because `name` sets both.
- **Ablations as small files.** A variant such as a different `K_norm` or loss weights becomes its own preset that overrides only those keys, while every default stays in the dataclass.

The rule from the top of this guide still holds: a preset sets values that differ from the defaults, and never copies a default.

---

## 5. How the merged `cfg` turns into Python objects

Once Hydra hands `cfg` to `train(cfg)` or `evaluate(cfg)`, the code dispatches on the **sub-group `name` fields**, not the top-level `cfg.name`:

| Config key | What consumes it |
| --- | --- |
| `cfg.name` | Names the training run directory (`runs/${name}/...`) and evaluation output stem (`results/<name>_<suite>_<time>`) |
| `cfg.model.name` | `build_model()` ([`kwm/registry.py`](../kwm/registry.py)) imports `kwm/models/<name>/` and passes the resolved `cfg.model` dict to its `build(cfg)`, which calls `Model.from_config(...)` |
| `cfg.data.name` | `build_datasets()` ([`kwm/data/datasets.py`](../kwm/data/datasets.py)) validates `cfg.data` against `PushTDataConfig` and builds `train`/`val` datasets |
| `cfg.suite.name` | `get_suite()` ([`kwm/registry.py`](../kwm/registry.py)) imports `kwm/suites/<name>.py` (`plan` or `viz`) and returns its `run` |
| `cfg.planner.name` | Checked by `cem_config()` ([`kwm/suites/common.py`](../kwm/suites/common.py)) to build `CEMConfig` (`dino_wm_cem`) or `BeliefCEMConfig` (`belief_cem`) and validate model compatibility |

When evaluating a previously trained run (`python -m kwm.eval run=runs/...`), [`kwm/eval.py`](../kwm/eval.py) loads `cfg.model` and `cfg.data` from that run's saved `<run>/config.yaml` via `load_run()`. Any `model.*` or `data.*` overrides passed on the command line are intercepted by `run_overrides()` and merged on top of the run's saved config; swapping a whole group (`model=...` or `data=...`) alongside `run=` raises an error.

---

## 6. Job config vs. Hydra config (`--cfg job`, `--cfg hydra`, `--cfg all`)

Hydra maintains **two separate config trees**:

- **Job config (`--cfg job`):** the `cfg` object passed to `main(cfg)` (`name`, `seed`, `data`, `model`, `train`, `planner`, `suite`, etc.).
- **Hydra config (`--cfg hydra`):** Hydra's own runtime configuration (the `hydra:` block in [`configs/train.yaml`](../configs/train.yaml) and [`configs/eval.yaml`](../configs/eval.yaml)). Hydra strips this out before calling `main(cfg)`, which is why the `hydra:` block does not appear in `--cfg job`.

In this repo, the `hydra:` block sets two things:

- **`hydra.run.dir`**: controls where Hydra writes its `.hydra/` metadata and logs (instead of cluttering the repo root with Hydra's default `outputs/` directory).
  - In `train.yaml`, `dir: runs/${name}/${now:%Y%m%d_%H%M%S}` creates the actual run folder; `output_dir()` in [`kwm/runs.py`](../kwm/runs.py) reads it via `HydraConfig.get().runtime.output_dir`.
  - In `eval.yaml`, `dir: ${results_dir}/.hydra/${now:%Y%m%d_%H%M%S}` tucks Hydra's metadata inside `results/.hydra/`.
- **`hydra.job.chdir: false`**: keeps the process working directory at the repo root instead of `cd`-ing into `hydra.run.dir`, so relative paths like `data/pusht_noise` and `checkpoints/pusht/model_latest.pth` keep working.

### Inspecting composed configs from the CLI

You can inspect the exact config Hydra builds without running training or evaluation:

```bash
# Print the job config passed to main(cfg), with ${...} interpolations resolved
uv run python -m kwm.train --cfg job --resolve
uv run python -m kwm.eval --cfg job --resolve

# Print Hydra's own runtime config (run.dir, chdir, etc.)
uv run python -m kwm.eval --cfg hydra

# Print both together
uv run python -m kwm.eval --cfg all

# Test what an override produces before running
uv run python -m kwm.eval suite=viz suite.goal_index=7 --cfg job --resolve
```
