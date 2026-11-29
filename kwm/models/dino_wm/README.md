# `kwm/models/dino_wm`

Port of the DINO-WM baseline (`gaoyuezhou/dino_wm@0a9492f`, MIT-licensed—see [LICENSE_DINO_WM](LICENSE_DINO_WM)). Submodule attribute names, image resizing, and normalization match upstream so the released `model_latest.pth` checkpoint loads with `strict=True` and reproduces paper numbers. See [`docs/subsystems/dino_wm_baseline.md`](../../../docs/subsystems/dino_wm_baseline.md) for architectural details.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `DinoWMConfig` and `CEMConfig` dataclasses (single source of truth for all DINO-WM and planner settings, types, and defaults) |
| [encoder.py](encoder.py) | `DinoV2Encoder`: frozen DINOv2 ViT-S/14 wrapper with DINO-WM's pre-encoder resize (`img_size` → `(img_size // 16) * 14`) and always-eval `.train()` override |
| [embeddings.py](embeddings.py) | `ProprioceptiveEmbedding`: `Conv1d(kernel_size=1)` per-step linear projections for chunked actions and proprioception |
| [predictor.py](predictor.py) | `frame_causal_mask`, `Attention` (explicit and fused `scaled_dot_product_attention` paths), `FeedForward`, `Transformer`, and `ViTPredictor` |
| [model.py](model.py) | `DinoWM` and `DinoWMBelief` (encoding, autoregressive `rollout`, teacher-forced `loss`, `init_belief`/`predict`/`correct`/`decode`, `configure_optimizers`, `train_window`, `trainable_state_dict`), plus `load_released_checkpoint()` with custom unpickling stand-ins for upstream pickled modules |
| [planning.py](planning.py) | `objective_last`, `plan_cem` (Cross-Entropy Method in normalized action space), `PlanningEnv` protocol, and `plan_mpc` (receding-horizon MPC with sticky success) |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.dino_wm` package |
| [LICENSE_DINO_WM](LICENSE_DINO_WM) | Upstream MIT license from `gaoyuezhou/dino_wm` |
