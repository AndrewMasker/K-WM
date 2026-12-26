# `kwm/models/kwm_lp`

Learned-target $L_p$ Knowledge-State World Model (**K-WM-Lp**): inherits the shared predict-correct filter (**P**, **C**, **R**) from [`kwm/models/kwm_core/`](../kwm_core/README.md), drops the multimodal observation decoder **D** completely, and grounds **K** through a jointly learned, stateless multimodal target encoder **E** (`TargetEncoder`) regularized by sliced 1D 2-Wasserstein RDMReg (`rdmreg.py`) and a thin content-query prediction head **H** (`ObsHead`). See [`docs/method_overview.md`](../../../docs/method_overview.md) and [`docs/subsystems/lp_grounding.md`](../../../docs/subsystems/lp_grounding.md).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `KWMLpConfig` (inherits `KWMCoreConfig`), `TargetEncoderConfig`, `ObsHeadConfig`, `RDMRegConfig`, and `LpLossConfig` (inherits `CoreLossConfig`); registered as the `kwm_lp_schema` Hydra schema for [`configs/model/kwm_lp.yaml`](../../../configs/model/kwm_lp.yaml) |
| [rdmreg.py](rdmreg.py) | `rep_relu` (`softplus` or `gelu` backward surrogate), exact closed-form `rectified_moments` and unit-variance `resolve_rdmreg_params`, on-device `sample_rdmreg_target`, and per-timestep sliced 1D 2-Wasserstein `rdmreg_loss` |
| [target_encoder.py](target_encoder.py) | Stateless multimodal target encoder **E** (`TargetEncoder`): own visual/proprio embeddings, `n_queries` learned pooling queries cross-attending over `[o_visual, o_proprio]`, 2-layer projector MLP (no dropout), and optional `RepReLU` |
| [obs_head.py](obs_head.py) | Content-query prediction head **H** (`ObsHead`): `n_queries` learned queries cross-attending into **K** (permutation-invariant over **K**), linear head, and optional `RepReLU` |
| [model.py](model.py) | `KWMLp(KWMBase)` (wires **E** and **H**, `encode_target`, `predict_target`, `target_dist`, `LpGoal`, `encode_goal`, `goal_cost`, and `L_obs` + `L_roll_obs` + `L_rdmreg` on top of `KWMBase._run_filter_losses`) and `build` |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.kwm_lp` package |
