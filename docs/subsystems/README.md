# Subsystems

One doc per subsystem of the K world model. The [method overview](../method_overview.md) covers the shared predict-correct filter (`kwm_core`) and our main comparison between frozen patch-token grounding (`kwm_patch`) and learned $L_p$ distribution-matched grounding (`kwm_lp`); [../stochastic_extension.md](../stochastic_extension.md) covers the future stochastic extension (**Q**, **S**, **F**, KL). Where a doc and the overview disagree, the overview wins until the doc is updated.

| Doc | Subsystem | One line |
| --- | --- | --- |
| [knowledge_state.md](knowledge_state.md) | **K** | The belief: `n_K` continuous tokens (`KWMBelief`, idempotent `K_norm`, plus future stochastic belief fields) |
| [prediction_model.md](prediction_model.md) | **P** | Predicts **K̂**ₜ₊₁ from **K**ₜ and an action chunk (`kwm_core/predictor.py`); what planning searches over |
| [correction_model.md](correction_model.md) | **C** | Writes a priced residual correction into **K̂**ₜ₊₁ from the observation (`kwm_core/corrector.py`) |
| [perception.md](perception.md) | Encoders and **R** | Frozen encoder gives **O**; `PerceptionReadout` (**R**) turns **O** into per-token and global perception tokens |
| [decoder.md](decoder.md) | **D**\_prop, **D**\_vis & $L_p$ | Shared proprioception readout **D**\_prop (`kwm_core/proprio.py`), visual patch head **D**\_vis (`kwm_patch/decoder.py`), and $L_p$ visual grounding (**E** in `kwm_lp/target_encoder.py`, **H** in `kwm_lp/obs_head.py`) |
| [lp_grounding.md](lp_grounding.md) | $L_p$ / RDMReg (`kwm_lp`) | How $L_p$ maximum-entropy priors, Rectified Laplace targets, random-slice + axis-aligned exact-quantile 1D 2-Wasserstein RDMReg, and stateless visual-only **E** work (`kwm/models/kwm_lp/`) |
| [training.md](training.md) | Losses and loop | Shared filter + proprio objective (`KWMBase._run_filter_losses`), visual grounding losses (`kwm_patch` vs. `kwm_lp`), and training loop |
| [planning.md](planning.md) | Planner | CEM over action chunks, run as receding-horizon MPC |
| [diagnostics.md](diagnostics.md) | Diagnostics | Rollout error against horizon, collapse signals, correction health, and pose probes |
| [dino_wm_baseline.md](dino_wm_baseline.md) | DINO-WM baseline | The port of DINO-WM behind the same interface: its state, predictor, loss, planner and released checkpoint |

The DINO-WM comparison is proposed in [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

## Data flow in one step

```
Kₜ ──┐
aₜ ──┼─► P ──► K̂ₜ₊₁ ──► R(K̂, Oₜ₊₁) ──► Zₜ₊₁ ──► C head ──► Kₜ₊₁ = norm(K̂ₜ₊₁ + Δₜ₊₁)
Oₜ₊₁ ──────────┘                                             │
                                                             ├─► Shared D_prop(Kₜ₊₁) vs oₜ₊₁^prop (L_prop)
                                                             └─► Visual grounding:
                                                                 kwm_patch: D_vis(Kₜ₊₁) vs Oₜ₊₁^vis (L_rec_viz; or L_pred_viz on K̂ₜ₊₁)
                                                                 kwm_lp:    H(K̂ₜ₊₁) vs E(Oₜ₊₁^vis) + RDMReg
Distance d(K̂ₜ₊₁, Kₜ₊₁) with opposite stop-gradients: L_dyn trains P, L_rep prices C
```

In imagination (planning and open-loop rollouts), **P** runs alone without **O**, **R**, or **C**.

## Shared conventions

- **Shapes** are written per batch element. B is batch size and T is the training window length.
- **Numbers** (sizes, loss weights, planner settings) live in code configs once implemented: DINO-WM's in `kwm/models/dino_wm/config.py`, K-WM's shared filter in `kwm/models/kwm_core/config.py`, K-WM-Patch's in `kwm/models/kwm_patch/config.py`, and K-WM-Lp's in `kwm/models/kwm_lp/config.py`. Unimplemented design numbers stay in [../method_overview.md](../method_overview.md) (or [../stochastic_extension.md](../stochastic_extension.md)).
- **Stop-gradient** is written sg(·).
- **Open questions** at the end of each doc are local to that subsystem. Cross-cutting ones stay in the overview.
