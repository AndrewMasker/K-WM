# Subsystems

One doc per subsystem of the K world model. The [method overview](../method_overview.md) covers the shared predict-correct filter (`kwm_core`) and our main comparison between reconstruction grounding (`kwm_rec`) and JEPA grounding (`kwm_jepa`); [../stochastic_extension.md](../stochastic_extension.md) covers the future stochastic extension (**Q**, **S**, **F**, KL). Where a doc and the overview disagree, the overview wins until the doc is updated.

| Doc | Subsystem | One line |
| --- | --- | --- |
| [knowledge_state.md](knowledge_state.md) | **K** | The belief: `n_K` continuous tokens (`KWMBelief`, idempotent `K_norm`, plus future stochastic belief fields) |
| [prediction_model.md](prediction_model.md) | **P** | Predicts **K̂**ₜ₊₁ from **K**ₜ and an action chunk (`kwm_core/predictor.py`); what planning searches over |
| [correction_model.md](correction_model.md) | **C** | Writes a priced residual correction into **K̂**ₜ₊₁ from the observation (`kwm_core/corrector.py`) |
| [perception.md](perception.md) | Encoders and **R** | Frozen encoder gives **O**; `PerceptionReadout` (**R**) turns **O** into per-token and global perception tokens |
| [decoder.md](decoder.md) | **D** and readout heads | Shared `ProprioReadout` (`kwm_core/proprio.py`), vision-only decoder **D** (`kwm_rec/decoder.py`), and planned JEPA grounding (**E**, **H**) |
| [training.md](training.md) | Losses and loop | Shared filter objective (`KWMBase._run_filter_losses`), visual grounding losses (`kwm_rec` vs. planned `kwm_jepa`), and training loop |
| [planning.md](planning.md) | Planner | CEM over action chunks, run as receding-horizon MPC |
| [diagnostics.md](diagnostics.md) | Diagnostics | Rollout error against horizon, collapse signals, correction health, and pose probes |
| [dino_wm_baseline.md](dino_wm_baseline.md) | DINO-WM baseline | The port of DINO-WM behind the same interface: its state, predictor, loss, planner and released checkpoint |
| [samples.md](samples.md) | **Q** and **S** *(future stochastic extension)* | Sample slots made by Slot Attention and categorical sample tokens |
| [fold_model.md](fold_model.md) | **F** *(future stochastic extension)* | Writes stochastic samples into **K̂** |

The DINO-WM comparison is proposed in [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

## Data flow in one step

```
Kₜ ──┐
aₜ ──┼─► P ──► K̂ₜ₊₁ ──► R(K̂, Oₜ₊₁) ──► Zₜ₊₁ ──► C head ──► Kₜ₊₁ = norm(K̂ₜ₊₁ + Δₜ₊₁)
Oₜ₊₁ ──────────┘                                             │
                                                             ├─► ProprioReadout ──► L_prop (shared)
                                                             └─► Visual grounding:
                                                                 kwm_rec:  D(Kₜ₊₁) vs Oₜ₊₁ (L_rec_viz)
                                                                 kwm_jepa: H(K̂ₜ₊₁) vs E(Oₜ₊₁) + RDMReg
Distance d(K̂ₜ₊₁, Kₜ₊₁) with opposite stop-gradients: L_dyn trains P, L_rep prices C
```

In imagination (planning and open-loop rollouts), **P** runs alone without **O**, **R**, or **C**.

## Shared conventions

- **Shapes** are written per batch element. B is batch size and T is the training window length.
- **Numbers** (sizes, loss weights, planner settings) live in code configs once implemented: DINO-WM's in `kwm/models/dino_wm/config.py`, K-WM's shared filter in `kwm/models/kwm_core/config.py`, and K-WM-Rec's in `kwm/models/kwm_rec/config.py`. Unimplemented design numbers stay in [../method_overview.md](../method_overview.md) (or [../stochastic_extension.md](../stochastic_extension.md)).
- **Stop-gradient** is written sg(·).
- **Open questions** at the end of each doc are local to that subsystem. Cross-cutting ones stay in the overview.
