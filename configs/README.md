# Configs

Hydra configuration entry points and config groups for training (`python -m kwm.train`) and evaluation (`python -m kwm.eval`).

Every setting, type, and default lives once in a Python dataclass ([`kwm/config/schema.py`](../kwm/config/schema.py), [`kwm/models/dino_wm/config.py`](../kwm/models/dino_wm/config.py), [`kwm/models/kwm_core/config.py`](../kwm/models/kwm_core/config.py) or [`kwm/models/kwm_patch/config.py`](../kwm/models/kwm_patch/config.py)). Each YAML file here lists its registered schema first in `defaults:` and only selects groups, links cross-group values via `${...}`, or sets experiment-specific overrides. Unknown keys and wrong types fail at startup. See [`docs/configs.md`](../docs/configs.md) for a step-by-step walkthrough.

## Contents

| Path | What it holds |
| --- | --- |
| [train.yaml](train.yaml) | Entry config for `python -m kwm.train` (`TrainSchema`), picking default `data`, `model`, and `experiment` groups plus Hydra run/sweep directory layout |
| [eval.yaml](eval.yaml) | Entry config for `python -m kwm.eval` (`EvalSchema`), picking default `data`, `model`, `planner`, `suite`, and `experiment` groups |
| [data/](data/README.md) | Dataset configs (`data=...`) |
| [model/](model/README.md) | Model configs (`model=...`) |
| [planner/](planner/README.md) | Planner configs (`planner=...`) |
| [suite/](suite/README.md) | Evaluation suite configs (`suite=...`) |
| [experiment/](experiment/README.md) | Global experiment presets (`experiment=...`) |
