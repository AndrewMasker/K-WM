# Subsystems

One doc per subsystem of the K world model. The [method overview](../method_overview.md) explains why the method is built this way; these docs pin down what each part takes in, what it returns, which losses touch it, and what is still undecided. Where a doc and the overview disagree, the overview wins until the doc is updated.

| Doc | Subsystem | One line |
| --- | --- | --- |
| [knowledge_state.md](knowledge_state.md) | **K** | The belief: N_k tokens, each a deterministic part K_d and a stochastic part K_s |
| [prediction_model.md](prediction_model.md) | P | Predicts K̂ₜ₊₁ from Kₜ and an action; the only model planning runs |
| [correction_model.md](correction_model.md) | C | Corrects P's prediction with the observation by sampling K_s; never writes K_d |
| [perception.md](perception.md) | Encoders and R | Frozen encoders give O; the readout R turns O into one perception token per knowledge token |
| [decoder.md](decoder.md) | D and readout heads | Recovers O from K (grounding loss and planning cost); content-query heads for proprioception and probes |
| [training.md](training.md) | Losses and loop | The objective, the KL balancing and free bits, the per-episode training loop |
| [planning.md](planning.md) | Planner | CEM over action chunks, scored on shared sampled worlds, run as receding-horizon MPC |
| [diagnostics.md](diagnostics.md) | Diagnostics | Rollout error against horizon, collapse signals, K_s health, capacity checks |

The DINO-WM comparison is proposed in [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

## Data flow in one step

```
Kₜ ──┐
     ├─► P ──► K̂ₜ₊₁ = (K_d,ₜ₊₁, π̂ₜ₊₁) ──┐
aₜ ──┘                                  ├─► R ──► Zₜ₊₁ ──► C head ──► πₜ₊₁ ──► sample K_s ──► Kₜ₊₁ ──► D ──► L_rec vs Oₜ₊₁
                         Oₜ₊₁ (frozen) ─┘
```

## Shared conventions

- **Shapes** are written per batch element. B is batch size and T is the training window length.
- **Defaults** listed in these docs are starting points copied from the overview, not tuned values. Change them in one place, the config, and update the doc's table.
- **Stop-gradient** is written sg(·).
- **Open questions** at the end of each doc are local to that subsystem. Cross-cutting ones stay in the overview.
