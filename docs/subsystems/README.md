# Subsystems

One doc per subsystem of the K world model. The [method overview](../method_overview.md) explains why the method is built this way; these docs pin down what each part takes in, what it returns, which losses touch it, and what is still undecided. Where a doc and the overview disagree, the overview wins until the doc is updated.

| Doc | Subsystem | One line |
| --- | --- | --- |
| [knowledge_state.md](knowledge_state.md) | **K** | The belief: N_k continuous tokens, plus the slots and C's probabilities kept beside them |
| [samples.md](samples.md) | **Q** and **S** | Sample slots made by Slot Attention from P's prediction, and the one-hot sample tokens drawn for them |
| [prediction_model.md](prediction_model.md) | P | Predicts K̂ₜ₊₁, the slots Q and its probabilities π̂ from Kₜ and an action; what planning searches over |
| [correction_model.md](correction_model.md) | C | Gives its probabilities π for each slot from the observation; outputs nothing else |
| [fold_model.md](fold_model.md) | F | Writes the step's samples into K̂; never sees the observation; one F for both loops |
| [perception.md](perception.md) | Encoders and R | Frozen encoders give O; the readout R turns O into one perception token per knowledge token |
| [decoder.md](decoder.md) | D and readout heads | Recovers O from K (grounding loss and planning cost); content-query heads for proprioception and probes |
| [training.md](training.md) | Losses and loop | The objective, the KL balancing and per-slot free bits, the per-episode training loop |
| [planning.md](planning.md) | Planner | CEM over action chunks, scored on shared sampled worlds, run as receding-horizon MPC |
| [diagnostics.md](diagnostics.md) | Diagnostics | Rollout error against horizon, collapse signals, sample and slot health, fold sensitivity, capacity checks |
| [dino_wm_baseline.md](dino_wm_baseline.md) | DINO-WM baseline | The port of DINO-WM behind the same interface: its state, predictor, loss, planner and released checkpoint |

The DINO-WM comparison is proposed in [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

## Data flow in one step

```
Kₜ ──┐
aₜ ──┼─► P ──► K̂ₜ₊₁, Qₜ₊₁, π̂ₜ₊₁
εₜ₊₁ ┘           │
                 ├─► R(K̂, Oₜ₊₁) ──► Zₜ₊₁ ──► C head(Q, K̂, Z) ──► πₜ₊₁ ──► Sₜ₊₁ ~ π
Oₜ₊₁ (frozen) ───┘                                                        │
                 K̂ₜ₊₁, Qₜ₊₁ ──────────────────────────────────────► F ◄───┘
                                                                     │
                                                                     ▼
                                                     Kₜ₊₁ ──► D ──► L_rec vs Oₜ₊₁
KL(π, π̂) per slot and group: L_dyn trains P, L_rep prices C
```

In imagination the same picture runs without O, R and C: S is drawn from π̂ instead.

## Shared conventions

- **Shapes** are written per batch element. B is batch size and T is the training window length.
- **Numbers** (sizes, loss weights, planner settings) are written only in the [method overview](../method_overview.md) until code exists; these docs point there instead of repeating them. Once code exists, each setting moves to its config dataclass and the docs point to it: DINO-WM's settings live in `kwm/models/dino_wm/config.py`, and deterministic K-WM's implemented architectural settings live in `kwm/models/kwm_det/config.py` (see [../det_method_overview.md](../det_method_overview.md)).
- **Stop-gradient** is written sg(·).
- **Open questions** at the end of each doc are local to that subsystem. Cross-cutting ones stay in the overview.
