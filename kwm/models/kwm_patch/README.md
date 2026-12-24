# `kwm/models/kwm_patch`

Frozen-target Knowledge-State World Model (**K-WM-Patch**): inherits the shared predict-correct filter (**P**, **C**, **R**) from [`kwm/models/kwm_core/`](../kwm_core/README.md), and grounds **K** via the multimodal observation decoder **D**—combining visual patch head **D**\_vis (`Decoder` in `decoder.py`) and proprioception head **D**\_prop (`ProprioReadout` in `proprio.py`) through `KWMPatch.decode`. See [`docs/method_overview.md`](../../../docs/method_overview.md).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `KWMPatchConfig` (inherits `KWMCoreConfig`), `ProprioReadoutConfig`, `DecoderConfig`, and `PatchLossConfig` (inherits `CoreLossConfig`); registered as the `kwm_patch_schema` Hydra schema for [`configs/model/kwm_patch.yaml`](../../../configs/model/kwm_patch.yaml) |
| [decoder.py](decoder.py) | Visual patch head **D**\_vis (`Decoder`) of multimodal **D**: cross-attention trunk (no self-attention among queries) decoding visual patches (with optional 1D/2D `patch_idx` subsampling) into `visual_dim` |
| [proprio.py](proprio.py) | Proprioception head **D**\_prop (`ProprioReadout`) of multimodal **D**: content-query cross-attention head on **K** returning `(B, d_proprio)` |
| [model.py](model.py) | `KWMPatch(KWMBase)` (wires **D**\_prop and **D**\_vis, exposes multimodal **D** via `decode`, `visual_target`, `read_proprio`, `PatchGoal`, `encode_goal`, `goal_cost`, `decode_random_patches`, and the visual + proprio decoding losses on top of `KWMBase._run_filter_losses`) and `build` |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.kwm_patch` package |

## Implementation status

- **Implemented and unit-tested (`tests/test_kwm_patch.py`, `tests/test_belief_planning.py`):** shared `kwm_core` filter components (`norms.py`, `blocks.py`, `embeddings.py`, `encoder.py`, `perception.py`, `predictor.py`, `corrector.py`, `base.py`), multimodal decoder heads **D**\_vis (`decoder.py`) and **D**\_prop (`proprio.py`), and `KWMPatch` construction, `from_config`, belief-planning interface (`init_belief`/`predict`/`correct`/`decode`/`encode_goal`/`goal_cost`/`open_loop_rollout`), and training-loss / gradient-flow invariants.
- **Trained and evaluated end to end (`tests/test_pipeline.py`):** the training contract (`loss`, `configure_optimizers`, `train_window`, `trainable_state_dict`) through `experiment=kwm_patch_pusht`, reloading from the run folder (`load_run`, including turning `load_encoder` back on for simulator evaluation), and evaluation through `planner=belief_cem` on both `suite=plan` and `suite=viz`.
