# `kwm/config`

Typed Hydra configuration schemas for top-level entry points and shared config groups.

This package intentionally stays `torch`-free so Hydra schemas can be registered and validated without importing PyTorch or model code.

## Contents

| File | What it holds |
| --- | --- |
| [schema.py](schema.py) | Dataclasses defining every key, type, and default for `TrainSchema`, `TrainSettings`, `EvalSchema`, `PushTDataConfig` (plus `ModalitiesConfig`/`ImageModalityConfig`), `PushTEnvConfig`, `PlanSuiteConfig`, and `VizSuiteConfig`, along with `register_schemas()` to load all schemas (including model and planner schemas from [`kwm/models/dino_wm/config.py`](../models/dino_wm/config.py)) into Hydra's `ConfigStore` |
| [`__init__.py`](__init__.py) | Package marker |
