# `kwm/models/kwm_lp`

Learned-target $L_p$ Knowledge-State World Model (**K-WM-Lp**): inherits the shared predict-correct filter (**P**, **C**, **R**) and proprioception readout (**D**\_prop) from [`kwm/models/kwm_core/`](../kwm_core/README.md), drops the visual patch decoder **D**\_vis, and grounds visual observations through a jointly learned, stateless visual-only target encoder **E** (`TargetEncoder`) regularized by random-slice + axis-aligned exact-quantile 1D 2-Wasserstein RDMReg (`rdmreg.py`) and a thin content-query prediction head **H** (`ObsHead`). See [`docs/method_overview.md`](../../../docs/method_overview.md) and [`docs/subsystems/lp_grounding.md`](../../../docs/subsystems/lp_grounding.md).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `KWMLpConfig` (inherits `KWMCoreConfig`), `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, and `LpLossConfig` (inherits `CoreLossConfig`); registered as the `kwm_lp_schema` Hydra schema for [`configs/model/kwm_lp.yaml`](../../../configs/model/kwm_lp.yaml) |
| [rdmreg.py](rdmreg.py) | `rep_relu` (`softplus` or `gelu` backward surrogate), exact closed-form `rectified_moments` and unit-variance `resolve_rdmreg_params`, on-device `sample_rdmreg_target`, exact `rdmreg_quantiles`, and per-timestep sliced + axis-aligned 1D 2-Wasserstein `rdmreg_loss_parts` / `rdmreg_loss` |
| [target_encoder.py](target_encoder.py) | Stateless visual-only target encoder **E** (`TargetEncoder`): own `VisualEmbedding`, `n_queries` learned pooling queries cross-attending over visual patch tokens, 2-layer projector MLP (no dropout), and optional `RepReLU` |
| [obs_head.py](obs_head.py) | Content-query visual prediction head **H** (`ObsHead`): `n_queries` learned queries cross-attending into **K** (permutation-invariant over **K**), linear head, and optional `RepReLU` |
| [model.py](model.py) | `KWMLp(KWMBase)` (wires visual **E** and **H** alongside inherited **D**\_prop, `encode_target`, `predict_target`, `target_dist`, `LpGoal(target, proprio)`, `encode_goal`, `alpha`-weighted `goal_cost`, and `L_obs` + `L_roll_obs` + `L_rdmreg` on top of `KWMBase._run_filter_losses`) and `build` |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.kwm_lp` package |
