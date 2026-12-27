# `tests`

Offline CPU test suite (`uv run pytest`) requiring zero network downloads.

## Contents

| File | What it holds |
| --- | --- |
| [conftest.py](conftest.py) | Shared pytest fixtures: `FakeDino` / `fake_dino` (replaces `torch.hub.load` with a tiny patch-averaging stand-in) and `make_fake_pusht` / `fake_pusht` (renders a small `pusht_noise`-layout dataset with the real `PushTEnv`) |
| [test_dino_wm.py](test_dino_wm.py) | Unit tests for `kwm.models.dino_wm`: shapes, causal masking, fused vs. explicit attention equivalence, step-by-step belief methods vs. `rollout`, teacher-forced loss, CEM/MPC planning, and released checkpoint unpickling |
| [test_kwm_patch.py](test_kwm_patch.py) | Unit tests for `kwm.models.kwm_core` and `kwm.models.kwm_patch`: idempotent K norms, zero-init identity, permutation equivariance/invariance, shared proprioception readout **D**\_prop (`ProprioReadout`), visual patch decoder **D**\_vis (`Decoder`) patch subsampling, `FilterRollout` gradient flow, attention readout, schema validation, and `KWMPatch` wiring |
| [test_kwm_lp.py](test_kwm_lp.py) | Unit and end-to-end tests for `kwm.models.kwm_lp`: torch-free config validation, `RepReLU` (`softplus`/`gelu`), unit post-rectification variance and sparsity of RDMReg targets, exact midpoint quantiles and axis-aligned + random-slice collapse resistance, visual-only stateless **E** (`TargetEncoder`) and permutation-invariant **H** (`ObsHead`), shared **D**\_prop + no **D**\_vis contract, step-0 wake-up and live `L_roll_obs` gradients, `alpha`-weighted `goal_cost` and CEM planning, checkpoint round-trip, `kwm.plot`, and `suite=diagnostics` / `suite=rollout` |
| [test_precision.py](test_precision.py) | Mixed-precision tests across `dino_wm`, `kwm_patch`, and `kwm_lp`: every loss term, logged loss entry, and planning cost stays float32 under bf16 autocast and matches the fp32 result |
| [test_belief_planning.py](test_belief_planning.py) | Unit tests for `kwm.planning` and model planning hooks (`KWMPatch` and `DinoWM` `encode_goal`/`goal_cost`, `n_plan_patches`, `plan_belief_cem` batching/parity with `dino_wm_cem`, and `plan_belief_mpc` step-by-step `predict`/`correct` filtering) |
| [test_pipeline.py](test_pipeline.py) | End-to-end tests composing real Hydra configs (`compose_cfg`, `TINY_MODEL`, `TINY_KWM_PATCH`, `TINY_KWM_LP`, `TINY_CEM`) across Push-T env, datasets, token cache, training (DINO-WM and K-WM-Patch), checkpoint resume, `eval` with `run=` overrides, `plan` and `viz` suites under both `dino_wm_cem` and `belief_cem`, finding models and suites by name (`kwm/registry.py`), and episode replay |
| [test_download.py](test_download.py) | Tests for `kwm.download` against a local in-process HTTP server (`FakeOSF`) mocking OSF's paginated JSON API and resumable zip/file downloads |
| [test_progress.py](test_progress.py) | Tests for console formatting, throttling, `stage()` timing, and `PlanReporter` output |
| [test_diagnostics_and_logging.py](test_diagnostics_and_logging.py) | Tests for `_MetricWindow`, training window mean/std & TensorBoard logging, `kwm.plot` single/multi-run figures, and `suite=diagnostics` (closed-loop stability, open-loop horizon error, RankMe/collapse, ridge pose probes, and PNG outputs) |
| [test_rollout_comparison.py](test_rollout_comparison.py) | Tests for `kwm/suites/probes.py` (`PatchPoseTransformer`, `resolve_model_visual_space`), `suite=rollout` across `DinoWM` and `KWMPatch` (LayerNorm/raw spaces, `closed_loop`/`single_frame` context, fail-loudly checks), and `kwm.plot_rollout` comparison figures |
| [test_split_panels.py](test_split_panels.py) | Tests for `kwm.split_panels`: splitting `suite=viz` and `suite=plan` outputs into clean or annotated single-panel PNGs/MP4s, composable `--state-dist` and `--outcome` video corner badges, non-overwriting timestamped output folders, `--goals`/`--modes`/`--render-size`, media-cropping fallback, and validation |
| [`__init__.py`](__init__.py) | Package marker |
