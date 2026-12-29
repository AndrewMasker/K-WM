# Diagnostics

What to measure to know whether K-WM works, and what each failure looks like. Every item here is implemented as a logged metric, the `suite=diagnostics` evaluation suite ([`kwm/suites/diagnostics.py`](../../kwm/suites/diagnostics.py), configured by `DiagnosticsSuiteConfig` in [`kwm/config/schema.py`](../../kwm/config/schema.py)), or the training curve plotter ([`kwm/plot.py`](../../kwm/plot.py)) rather than a one-off notebook. See [../method_overview.md](../method_overview.md#diagnostics).

```bash
# Plot training curves (mean +/- std bands + validation) for one or more runs:
uv run python -m kwm.plot runs/kwm_patch_pusht/<time>
# Run K-WM filter diagnostics (closed-loop stability, collapse/RankMe, grounding health, K probes):
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=diagnostics
uv run python -m kwm.eval run=runs/kwm_lp_pusht/<time> suite=diagnostics
# Compare DINO-WM vs. K-WM-Patch open-loop visual-patch rollouts in one shared DINOv2 space:
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth suite=rollout name=dino_wm
uv run python -m kwm.eval run=runs/kwm_patch_pusht/<time> suite=rollout name=kwm_patch
uv run python -m kwm.plot_rollout results/dino_wm_rollout_<time> results/kwm_patch_rollout_<time> \
    --labels "DINO-WM" "K-WM-Patch" --out rollout_comparison.png
```

## Rollout error against horizon (first diagnostic)

From the real-loop belief on held-out episodes, roll **P** open-loop for H steps with the real actions and measure prediction error as a function of horizon `1..H`:

- **Observation grounding error:** shared **D**\_prop(`K_hat`) vs. `O["proprio"]` (`proprio_mse`) for both variants, paired with **D**\_vis(`K_hat`) vs. `visual_target(O["visual"])` (`visual_mse`) for `kwm_patch` or elementwise MSE `H(K_hat)` vs. `E(O_vis)` (`obs_mse`) for `kwm_lp`.
- **Baselines on the same plot:** predicting the mean observation target, and predicting "nothing changes" (the last real observation).
- **Cross-model visual-patch comparison (`suite=rollout` + `kwm.plot_rollout`):** [`kwm/suites/rollout.py`](../../kwm/suites/rollout.py) (configured by `RolloutSuiteConfig` in [`kwm/config/schema.py`](../../kwm/config/schema.py)) evaluates any patch-predicting model (`DinoWM`, `KWMPatch`) in one shared DINOv2 patch space (`suite.viz_target_layernorm`) using one shared frozen `PatchPoseTransformer` ([`kwm/suites/probes.py`](../../kwm/suites/probes.py)) fit purely on real training-split DINOv2 patches. This removes per-model probe asymmetry across `h = 0..H` for pusher position (px), T-block position (px), T-block orientation (deg), and visual patch MSE. Models trained with `decoder.viz_target_layernorm=true` fail loudly under `suite.viz_target_layernorm=false`, models without a visual patch decoder (`kwm_lp`) fail loudly with a hint to use `suite=diagnostics` or `suite=plan`, and [`kwm/plot_rollout.py`](../../kwm/plot_rollout.py) fails loudly if runs being compared differ in protocol.

## Collapse signals

| Signal | Means |
| --- | --- |
| Readout attention entropy (`return_attn=True` on `Corrector` / `PerceptionReadout`) near `log(n_patches + n_proprio)` | **R**'s keys went uniform |
| Per-dimension std of `z_obs`, `z_glob`, or **K** falling toward zero | Constant perception or knowledge tokens |
| Effective rank of **K** (RankMe) shrinking | **K** collapsed to a few directions |
| `L_pred_viz` / `L_rec_viz` stuck near the mean-patch baseline (`kwm_patch`) | **D**\_vis learned the background and nothing else |
| T-block pose probe error high or stagnant while pusher probe error is low and `L_rdmreg` looks healthy (`kwm_lp`) | **E** may be encoding the visible pusher and ignoring the T-block, which RDMReg cannot detect (see [lp_grounding.md](lp_grounding.md)) |
| `e` std, RankMe, or `L_obs` / mean-target baseline near 1, or active-coordinate fraction (`e_l0`, `e_hat_l0`) / dead or always-on fractions miscalibrated (`kwm_lp`) | `RepReLU` / RDMReg weight or target distribution miscalibrated |

## Correction health (`kwm_core`)

| Signal | Likely cause | Response |
| --- | --- | --- |
| `delta_K_norm` large on frame 0, small in free motion, spikes at contacts | Healthy Kalman-like innovation | Keep going |
| `d_dyn` stuck at or below `loss.tau` while visual loss stays high | **C** is copying **P** and ignoring observations | Lower `loss.l_rep` or raise `loss.tau` |
| `d_dyn` high and open-loop rollouts poor | **C** is encoding detail **P** cannot anticipate | Raise `loss.l_rep` or `corrector.noise_scale` slightly |
| `delta_K_norm` stays high in static scenes | **C** is encoding observation noise | Lower visual grounding weight relative to `l_rep`, or ablate PCA (`kwm_patch`) |

## What K spends capacity on

- **Pose probes (directly comparable across `kwm_patch` and `kwm_lp`).** Stop-gradient readouts from **K** to T-block pose and pusher pose, run in two complementary forms on both closed-loop val states and open-loop rollouts:
  - **Pooled ridge:** closed-form linear ridge on permutation-invariant `[mean, max, min, std]` statistics over **K**'s token axis (measures globally linear readability).
  - **Cross-attention:** a 1-layer, no-MLP multi-head cross-attention probe (`suite.probe_attn_heads`, tracking the model's decoder/obs-head head count by default) that measures content-addressable readability and reports per-target attention entropy plus pusher/T-block slot overlap.
  - Training loss falling while both probes stagnate means **K** is spending capacity on irrelevant variation (or, in `kwm_lp`, static background cues); ridge staying weak while cross-attention is strong indicates slot-specialized content addressing.
- **Patch error map (`kwm_patch`, `patch_error_map.png`).** `L_rec_viz` per patch averaged over a batch and drawn on the image: remaining error should sit on hard-to-predict, task-relevant regions (pusher and T block).
- **Target health plot (`kwm_lp`, `lp_target_health.png`).** Compares the empirical marginal distribution of `e = E(O_vis)` against the exact analytical target prior (showing active fraction when rectified), per-coordinate active rate (`l0`), and per-coordinate std vs. the unit-variance target.

## Rollout stability

| Risk | Watch |
| --- | --- |
| Scale drift | Token norms against rollout length, after **P** and after **C** |
| Drift in static quantities | Stop-gradient probes of slow properties (e.g. friction, if varied) along open-loop rollouts |
| Planner exploitation | Imagined cost of the chosen plan against the real cost after executing it |
