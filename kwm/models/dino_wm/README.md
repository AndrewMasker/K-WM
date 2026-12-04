# `kwm/models/dino_wm`

Port of the DINO-WM baseline (`gaoyuezhou/dino_wm@0a9492f`, MIT-licensed—see [LICENSE_DINO_WM](LICENSE_DINO_WM)). Submodule attribute names, image resizing, and normalization match upstream so the released `model_latest.pth` checkpoint loads with `strict=True` and reproduces paper numbers. See [`docs/subsystems/dino_wm_baseline.md`](../../../docs/subsystems/dino_wm_baseline.md) for architectural details.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `DinoWMConfig` and `CEMConfig` dataclasses (single source of truth for all DINO-WM and planner settings, types, and defaults) |
| [encoder.py](encoder.py) | `DinoV2Encoder`: frozen DINOv2 ViT-S/14 wrapper with DINO-WM's pre-encoder resize (`img_size` → `(img_size // 16) * 14`) and always-eval `.train()` override |
| [embeddings.py](embeddings.py) | `ProprioceptiveEmbedding`: `Conv1d(kernel_size=1)` per-step linear projections for chunked actions and proprioception |
| [predictor.py](predictor.py) | `frame_causal_mask`, `Attention` (explicit and fused `scaled_dot_product_attention` paths), `FeedForward`, `Transformer`, and `ViTPredictor` |
| [model.py](model.py) | `DinoWM`, `DinoWMBelief`, and `DinoWMGoal` (encoding, autoregressive `rollout`, teacher-forced `loss`, `init_belief`/`predict`/`rollout_belief`/`correct`/`decode`/`encode_goal`/`goal_cost`, `configure_optimizers`, `train_window`, `trainable_state_dict`), plus `load_released_checkpoint()` with custom unpickling stand-ins for upstream pickled modules |
| [planning.py](planning.py) | `objective_last`, `plan_cem` (Cross-Entropy Method in normalized action space), `PlanningEnv` protocol, and `plan_mpc` (receding-horizon MPC with sticky success) |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.dino_wm` package |
| [LICENSE_DINO_WM](LICENSE_DINO_WM) | Upstream MIT license from `gaoyuezhou/dino_wm` |

## Parity vs. framework vs. belief interface

Code in this package serves three distinct roles (plus math-preserving speedups). When using `dino_wm` as a reference for a new model, only the framework contract and belief-planning interface carry over:

| Role | Where it lives | Why it is here |
| --- | --- | --- |
| **DINO-WM paper & checkpoint parity** | [encoder.py](encoder.py), [embeddings.py](embeddings.py), [predictor.py](predictor.py), [planning.py](planning.py); in [model.py](model.py): submodule names, `_visual`/`_proprio`/`_action`, `encode_obs`, `encode_act`, `_tile`, `encode`, `separate_emb`, `replace_actions_from_z`, `predict_z`, `rollout`, the teacher-forced MSE inside `loss`, and `load_released_checkpoint` (`_StandIn` / `_RemapUnpickler`); in [config.py](config.py): `checkpoint`, DINO-WM architecture/LR fields, and `CEMConfig` | Ported from `gaoyuezhou/dino_wm@0a9492f` so the released `model_latest.pth` loads with `strict=True` and reproduces paper numbers. Specific to DINO-WM. |
| **Framework contract** | [`__init__.py`](__init__.py) (`build`), [config.py](config.py) (`DinoWMConfig` schema with `name` and `frameskip`), and in [model.py](model.py): `from_config`, `loss`, `configure_optimizers`, `train_window`, plus optional `trainable_state_dict` and `configure_perf` | Duck-typed entry points called by [`kwm/registry.py`](../../registry.py), [`kwm/train.py`](../../train.py), [`kwm/runs.py`](../../runs.py), [`kwm/perf.py`](../../perf.py), and the eval suites. |
| **Belief-planning adapter** | [model.py](model.py): `DinoWMBelief`, `DinoWMGoal`, `init_belief`, `predict`, `rollout_belief`, `correct`, `decode`, `encode_goal`, `goal_cost` | Not in upstream DINO-WM and not called by [planning.py](planning.py). Wraps DINO-WM's sliding frame window as a predict/correct filter (`correct` overwrites the last frame; `decode` slices off the last frame; `rollout_belief` reuses `rollout`'s KV-cache path) so DINO-WM can run inside the shared belief planner (`planner=belief_cem`) at full speed. |
| **Math-preserving speedups** | [predictor.py](predictor.py) (`sdpa`/`flex` attention, `forward_last`, `forward_cached` KV cache, `compile_transformer`), [model.py](model.py) (`_predict_next`, `_rollout_z` KV-cache path in `rollout` and `rollout_belief`), [planning.py](planning.py) (`_score_batched`, `batch_goals`, `rollout_batch_size`) | Added by this repo for GPU throughput without changing DINO-WM's outputs. |
