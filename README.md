# K-WM
Latent belief world model.

The agent's belief is a set of continuous knowledge tokens **K**. A prediction model **P** moves it forward from an action, and a correction model **C** (with perception readout **R**) writes what the observation changes as a priced residual into **P**'s prediction. On top of that shared filter core (`kwm_core`), we compare two JEPA grounding approaches: **frozen-target** grounding via a multimodal observation decoder **D** (decoding frozen spatial DINOv2 patches **D**\_vis + proprioception **D**\_prop, `kwm_patch`) versus **learned-target** grounding (jointly learning a stateless **$L_p$** distribution-matched target encoder **E** over the full multimodal observation with prediction head **H**, `kwm_lp`).

- Architecture: [docs/general_architecture.md](docs/general_architecture.md)
- CLI guide: [docs/cli_guide.md](docs/cli_guide.md)
- Performance: [docs/performance.md](docs/performance.md)
- Method: [docs/method_overview.md](docs/method_overview.md) (future stochastic extension: [docs/stochastic_extension.md](docs/stochastic_extension.md))
- Subsystems: [docs/subsystems/](docs/subsystems/README.md)
- Experiments: [docs/experiments/](docs/experiments/README.md)

## Quick start

```bash
uv sync && uv run pytest
uv run python -m kwm.download   # DINO-WM's Push-T checkpoint and dataset from OSF
# DINO-WM's released Push-T checkpoint, DINO-WM's planning protocol (needs a GPU):
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth
# One goal, saved as a video:
uv run python -m kwm.eval suite=viz suite.goal_index=7 model.checkpoint=checkpoints/pusht/model_latest.pth
# Retrain DINO-WM:
uv run python -m kwm.train
# Train K-WM-Patch or K-WM-Lp (from videos by default, no token cache needed), plot curves, and evaluate:
uv run python -m kwm.train experiment=kwm_patch_pusht
uv run python -m kwm.train experiment=kwm_lp_pusht
uv run tensorboard --logdir runs/
uv run python -m kwm.plot runs/kwm_patch_pusht/<time>
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=diagnostics
uv run python -m kwm.eval run=runs/kwm_lp_pusht/<time> suite=diagnostics
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth suite=rollout name=dino_wm
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=rollout name=kwm_patch
uv run python -m kwm.plot_rollout results/dino_wm_rollout_<time> results/kwm_patch_rollout_<time>
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> planner=belief_cem
uv run python -m kwm.eval run=runs/kwm_lp_pusht/<time> planner=belief_cem
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=viz suite.goal_index=7 planner=belief_cem
```

DINO-WM on Push-T is the default experiment, so the DINO-WM commands need no `experiment=`. See [docs/subsystems/dino_wm_baseline.md](docs/subsystems/dino_wm_baseline.md#running-it) for what the download fetches, training and the token cache.

## Code layout

The DINO-WM baseline, shared belief planner (`planner=belief_cem`), and the pipeline they run on are complete. The shared K-WM predict-correct filter and proprioception readout live in `kwm/models/kwm_core/`, the patch-grounded variant lives in `kwm/models/kwm_patch/` (`experiment=kwm_patch_pusht`), and the learned-target $L_p$ variant lives in `kwm/models/kwm_lp/` (`experiment=kwm_lp_pusht`), both training and evaluating (`planner=belief_cem` on `suite=plan`, `suite=viz`, and `suite=diagnostics`, plus `suite=rollout` for visual-patch models) through the shared pipeline. The future stochastic extension is designed in `docs/` with no code yet.

```
kwm/
  train.py  eval.py      entry points (python -m kwm.train / kwm.eval)
  plot.py                training curve plotter (python -m kwm.plot <run_dir>...)
  plot_rollout.py        open-loop visual-patch rollout comparison plotter (python -m kwm.plot_rollout <dir>...)
  split_panels.py        split viz/plan outputs into single-panel PNGs/MP4s (python -m kwm.split_panels <dir>)
  perf.py                precision, attention backend, torch.compile, fused AdamW
  registry.py            finds a model or suite from its config name (name = module name)
  runs.py                run folders: config, metrics, checkpoints
  progress.py            console status lines
  download.py            DINO-WM's dataset and checkpoint from OSF
  config/schema.py       typed top-level settings (TrainSchema, EvalSchema, PerfSettings)
  data/                  pusht.py (normalization stats, image pipeline), datasets.py, cache.py
  envs/                  base.py (batch env), pusht.py (the simulator)
  planning/              model-agnostic belief CEM + predict/correct MPC (config.py, belief_cem.py)
  models/dino_wm/        DINO-WM, ported from its released code: config.py (every setting and its default),
                         model.py, predictor.py, embeddings.py, encoder.py, planning.py
  models/kwm_core/       Shared K-WM filter & proprio library (no build()): config.py (KWMCoreConfig,
                         ProprioReadoutConfig, CoreLossConfig), norms.py, blocks.py, embeddings.py, encoder.py,
                         perception.py, predictor.py, corrector.py, proprio.py (D_prop), base.py
  models/kwm_patch/      Patch-grounded K-WM: config.py (KWMPatchConfig, DecoderConfig, PatchLossConfig),
                         decoder.py (D_vis), model.py (KWMPatch, PatchGoal; decode = D_vis + D_prop)
  models/kwm_lp/         Learned-target Lp K-WM: config.py (KWMLpConfig, TargetEncoderConfig,
                         ObsHeadConfig, RDMRegConfig, LpLossConfig), rdmreg.py (RepReLU + RDMReg),
                         target_encoder.py (visual-only E), obs_head.py (H), model.py (KWMLp, LpGoal)
  suites/                plan.py, viz.py (one goal as a video), diagnostics.py (K-WM health/rollout/probe suite),
                         rollout.py (model-agnostic open-loop visual-patch rollout suite), probes.py (shared probes),
                         common.py (shared helpers), episodes.py (saved episodes)
configs/                 train.yaml, eval.yaml, and groups data/ model/ planner/ suite/ experiment/
tests/                   test_dino_wm.py, test_kwm_patch.py, test_kwm_lp.py, test_precision.py, test_belief_planning.py,
                         test_pipeline.py, test_download.py, test_progress.py, test_diagnostics_and_logging.py,
                         test_rollout_comparison.py, test_split_panels.py
```

Every setting is defined once in a dataclass (DINO-WM's in `kwm/models/dino_wm/config.py`, the belief planner's in `kwm/planning/config.py`, K-WM's shared filter in `kwm/models/kwm_core/config.py`, K-WM-Patch's in `kwm/models/kwm_patch/config.py`, K-WM-Lp's in `kwm/models/kwm_lp/config.py`, the top level plus data and suite groups in `kwm/config/schema.py`). Hydra checks the YAML and the command line against the dataclasses, so a misspelled key or wrong type fails at startup.
