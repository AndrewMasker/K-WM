# Model Configs

Hydra `model` config group (selected with `model=<name>`). Each YAML binds to a model's typed config dataclass and uses `${data.*}` interpolations so model dimensions stay synchronized with the selected dataset.

## Contents

| File | Schema | What it configures |
| --- | --- | --- |
| [dino_wm.yaml](dino_wm.yaml) | `DinoWMConfig` ([`kwm/models/dino_wm/config.py`](../../kwm/models/dino_wm/config.py)) | DINO-WM baseline, linking `action_dim`, `frameskip`, `proprio_dim`, `n_patches`, and `visual_dim` to the active `data` group |
| [kwm_patch.yaml](kwm_patch.yaml) | `KWMPatchConfig` ([`kwm/models/kwm_patch/config.py`](../../kwm/models/kwm_patch/config.py)) | Patch-decoding K-WM, with the same five `data` links; its sub-configs (`model.perception.*`, `model.predictor.*`, `model.corrector.*`, `model.proprio_readout.*`, `model.decoder.*`, `model.loss.*`) are set from the command line or an experiment preset |
| [kwm_lp.yaml](kwm_lp.yaml) | `KWMLpConfig` ([`kwm/models/kwm_lp/config.py`](../../kwm/models/kwm_lp/config.py)) | Learned-target $L_p$ K-WM (no visual patch decoder), with the same five `data` links; its sub-configs (`model.perception.*`, `model.predictor.*`, `model.corrector.*`, `model.proprio_readout.*`, `model.target_encoder.*`, `model.obs_head.*`, `model.rdmreg.*`, `model.loss.*`) are set from the command line or an experiment preset |
