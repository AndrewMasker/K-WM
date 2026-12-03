# `kwm/models/kwm_patch`

Patch-decoding Knowledge-State World Model (**K-WM-Patch**): inherits the shared predict-correct filter (**P**, **C**, **R**, and standalone `ProprioReadout`) from [`kwm/models/kwm_core/`](../kwm_core/README.md) and grounds **K** visually with the vision-only patch decoder **D** against frozen encoder tokens **O**. See [`docs/method_overview.md`](../../../docs/method_overview.md).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `KWMPatchConfig` (inherits `KWMCoreConfig`), `DecoderConfig`, and `PatchLossConfig` (inherits `CoreLossConfig`); registered as the `kwm_patch_schema` Hydra schema for [`configs/model/kwm_patch.yaml`](../../../configs/model/kwm_patch.yaml) |
| [decoder.py](decoder.py) | Vision-only `Decoder` (**D**): cross-attention trunk (no self-attention among queries) decoding visual patches (with optional 1D/2D `patch_idx` subsampling) into `visual_dim` |
| [model.py](model.py) | `KWMPatch(KWMBase)` (wires `Decoder`, `visual_target`, `decode`, `decode_random_patches`, and the visual patch-decoding terms on top of `KWMBase._run_filter_losses`) and `build` |
| [`__init__.py`](__init__.py) | Public exports for the `kwm.models.kwm_patch` package |

## Implementation status

- **Implemented and unit-tested (`tests/test_kwm_patch.py`):** shared `kwm_core` filter components (`norms.py`, `blocks.py`, `embeddings.py`, `encoder.py`, `perception.py`, `predictor.py`, `corrector.py`, `proprio.py`, `base.py`), vision-only `Decoder`, and `KWMPatch` construction, `from_config`, belief-planning adapter (`init_belief`/`predict`/`correct`/`decode`/`open_loop_rollout`), and training-loss / gradient-flow invariants.
- **Trained end to end (`tests/test_pipeline.py::test_kwm_patch_trains_from_cache_and_reloads_from_its_run_folder`):** the training contract (`loss`, `configure_optimizers`, `train_window`, `trainable_state_dict`) through `experiment=kwm_patch_pusht`, the Hydra schema (`kwm_patch_schema` in `kwm/config/schema.py`, `configs/model/kwm_patch.yaml`), and reloading from the run folder (`load_run`, including turning `load_encoder` back on for simulator evaluation).
- **In progress:** belief-based CEM planner integration, so `kwm.eval` can evaluate K-WM variants.
