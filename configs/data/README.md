# Data Configs

Hydra `data` config group (selected with `data=<name>`). Each YAML binds to a typed dataclass schema in [`kwm/config/schema.py`](../../kwm/config/schema.py) and describes dataset paths, cache settings, and observation/action dimensions.

## Contents

| File | Schema | What it configures |
| --- | --- | --- |
| [pusht_dinowm.yaml](pusht_dinowm.yaml) | `PushTDataConfig` ([`kwm/config/schema.py`](../../kwm/config/schema.py)) | DINO-WM's `pusht_noise` dataset (`train/` and `val/` splits, optional token cache, and Push-T image/action/proprio dimensions) |
