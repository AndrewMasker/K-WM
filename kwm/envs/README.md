# `kwm/envs`

Simulator interface and the Push-T environment.

Everything crossing this package's boundary uses the environment's own units (for Push-T: board pixels for states/proprio and `pixels / action_scale` for relative actions). Model normalization lives outside in [`kwm/data/pusht.py`](../data/pusht.py) and [`kwm/suites/suites.py`](../suites/suites.py).

## Contents

| File | What it holds |
| --- | --- |
| [base.py](base.py) | `BatchEnv` protocol (`prepare`, `rollout`, `step`, `eval_state`), `SerialBatchEnv` (steps independent episodes in-process and stacks along axis 0), and `make_env()` factory (fails loudly on unknown env names or keys) |
| [pusht.py](pusht.py) | Exact PyMunk + Pygame port of DINO-WM's Push-T simulator (`PushTEnv`, `DrawOptions`), including its 512 × 512 board physics, PD controller, rendering pipeline, and `eval_state` success test |
| [`__init__.py`](__init__.py) | Package marker |
