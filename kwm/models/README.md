# `kwm/models`

World model implementations. Each folder is one model, and its name is the model's `name` in the config: [`kwm/registry.py`](../registry.py) imports `kwm/models/<name>/` and calls the `build(cfg)` its `__init__.py` exports.

Each model package defines its own `torch`-free config dataclass (registered in [`kwm/config/schema.py`](../config/schema.py)) and implements the duck-typed model contract used by [`kwm/train.py`](../train.py) and [`kwm/runs.py`](../runs.py) (`from_config`, `loss`, `configure_optimizers`, `train_window`, and optional `trainable_state_dict`).

## Contents

| Folder | What it holds |
| --- | --- |
| [dino_wm/](dino_wm/README.md) | Port of the DINO-WM baseline (`gaoyuezhou/dino_wm@0a9492f`), including its config, encoder, embeddings, ViT predictor, released checkpoint loader, and CEM/MPC planner |
| [kwm_core/](kwm_core/README.md) | Shared K-WM filter & proprioception library (no `build()`): `KWMCoreConfig`, `ProprioReadoutConfig`, `CoreLossConfig`, idempotent K norms, shared transformer blocks, embeddings, frozen DINOv2 encoder, perception readout R, predictor P, corrector C, shared proprioception readout **D**\_prop (`ProprioReadout`), and `KWMBase` / `KWMBelief` / `FilterRollout` |
| [kwm_patch/](kwm_patch/README.md) | Frozen-target K-WM (`model=kwm_patch`): `KWMPatchConfig`, `DecoderConfig`, `PatchLossConfig`, visual patch head **D**\_vis (`Decoder`), and `KWMPatch(KWMBase)` combining **D**\_vis with shared **D**\_prop (`decode`) |
| [kwm_lp/](kwm_lp/README.md) | Learned-target $L_p$ K-WM (`model=kwm_lp`): `KWMLpConfig`, `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, `LpLossConfig`, `RepReLU` and sliced + axis-aligned RDMReg (`rdmreg.py`), stateless visual-only target encoder **E** (`TargetEncoder`), content-query readout **H** (`ObsHead`), and `KWMLp(KWMBase)` sharing **D**\_prop from `kwm_core` |
