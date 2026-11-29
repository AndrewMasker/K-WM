# `kwm/models`

World model implementations registered via `@register_model` in [`kwm/components.py`](../components.py).

Each model package defines its own `torch`-free config dataclass (registered in [`kwm/config/schema.py`](../config/schema.py)) and implements the duck-typed model contract used by [`kwm/train.py`](../train.py) and [`kwm/runs.py`](../runs.py) (`from_config`, `loss`, `configure_optimizers`, `train_window`, and optional `trainable_state_dict`).

## Contents

| Folder | What it holds |
| --- | --- |
| [dino_wm/](dino_wm/README.md) | Port of the DINO-WM baseline (`gaoyuezhou/dino_wm@0a9492f`), including its config, encoder, embeddings, ViT predictor, released checkpoint loader, and CEM/MPC planner |
