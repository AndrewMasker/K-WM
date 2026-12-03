# Training

Training runs over single episodes with backpropagation through a window of a few dozen steps. This doc covers the objective, how each term is computed, and the loop.

## Objective

$$
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{roll}\,\mathcal{L}_{roll} + \lambda_{dyn}\,\mathcal{L}_{dyn} + \lambda_{rep}\,\mathcal{L}_{rep} + \lambda_{prop}\,\mathcal{L}_{prop} + \lambda_{var}\,\mathcal{L}_{var}
$$

| Term | Computed as | Trains | Weight to start |
| --- | --- | --- | --- |
| L_rec | MSE(D(Kₜ₊₁), target(Oₜ₊₁)) on M sampled patches, with Kₜ₊₁ = F(K̂, Q, S) and S ~ π | D, F, C and R through the straight-through sample, P through K̂ and Q | 1 |
| L_roll | min over N rollouts of the decoder loss along an imagined horizon | P, F, D | per run, low |
| L_dyn | KL(sg(π) ‖ π̂), per slot and group, summed | P | 0.5 |
| L_rep | KL(π ‖ sg(π̂)) | C, R | 0.1 |
| L_prop | MSE(proprio head(K), measured agent state) | heads, and K through P and F | 1 |
| L_var | mean of relu(τ − std) per dimension, for Z and for the knowledge tokens, per token, across the batch | R, P, F | 1 |

**One rule.** Learned quantities (Z, K) can be inputs, but at least one target must be fixed. O is that target. Never add a loss whose target is Z or K without a stop-gradient and a fixed anchor.

### KL details

- Computed once per step and used twice with the stop-gradient on opposite sides.
- Well defined because P and C read the same slots Q (see [samples.md](samples.md)).
- **Free bits.** The KL is clipped below a floor, `max(kl, free_bits)`, applied to each of L_dyn and L_rep as DreamerV3 does. The floor is set **per slot**, so changing N_s does not change what a bit costs; start at 0.0625 nat per slot, which is 1 nat per step in total at the starting N_s = 16 (DreamerV3's total).
- Whether to apply the 1% uniform mix inside the KL is open; DreamerV3 does, and it prevents spikes when C picks an option P gave near-zero probability.
- An EMA copy of C as P's target is the fallback if balancing is not stable.

### L_roll details

From the same belief (K̂, Q, π), imagine N open-loop rollouts: P makes slots and probabilities, a sample is drawn from π̂, and F folds it. Decode each along the horizon and compare against the real observations. Only the closest rollout's loss is backpropagated. Run it every few steps. The horizon grows during training. Guard against stale samples with a small loss on all samples, or by watching the entropy of π̂.

There is no plain decoder loss on a single imagined state. It would punish P whenever it sampled a branch the data did not take.

### Latent overshooting (if rollouts drift)

The same KL between P's k-step prediction and C's probabilities k steps later, at a lower weight. Both must use the same slots, so make C's slots for that step from the same imagined K̂ and noise as P's.

## Loop

```
K ← draws from the learned Gaussian                 # N_k tokens
for t in window (t = −1 is the first frame O₀):
    ε ← slot noise                                   # shared by P, C, F this step
    K̂, Q, π̂ ← P(K + noise, a_t, ε)                  # predict (first step: no action)
    π ← C(K̂, Q, O_{t+1})                             # correct
    S ← sample(π)                                    # straight-through, 1% mix
    K' ← F(K̂, Q, S)                                  # fold
    losses += L_rec(D(K'), O_{t+1}) + KL terms(π, π̂) + L_prop(K') + L_var(Z, K')
    every k steps: losses += λ_roll · L_roll from (K̂, Q, π)
    K ← K'
backprop through the window; carry K detached into the next window of the same episode
```

**First step.** The first step has to bring in the whole scene, and one step adds at most N_s · n_g · log₂ n_c bits, 512 at the starting sizes. It may draw more slots than later steps, or be replaced by a burn-in over a few frames and actions.

## Shared filter & K-WM-Rec implementation (`kwm_core`, `kwm_rec`)

The implemented training loop and objective are in [../method_overview.md](../method_overview.md#training-loop):

- **Shared filter pass (`KWMBase._run_filter_losses` in [`kwm/models/kwm_core/base.py`](../../kwm/models/kwm_core/base.py)):** runs the closed-loop filter and open-loop rollouts, computes `L_prop`, `L_dyn`, `L_rep`, `L_var`, `L_roll_match`, and `L_roll_prop` (weights and floors in `CoreLossConfig`, [`kwm/models/kwm_core/config.py`](../../kwm/models/kwm_core/config.py)), and returns an autograd-connected `FilterRollout` (`K_closed`, `K_hat_closed`, `K_open`).
- **Reconstruction grounding (`KWMRec.loss` in [`kwm/models/kwm_rec/model.py`](../../kwm/models/kwm_rec/model.py)):** adds `L_rec_viz` and `L_roll_rec_viz` on `loss.n_rec_patches` random visual patches (`RecLossConfig` in [`kwm/models/kwm_rec/config.py`](../../kwm/models/kwm_rec/config.py)).
- **JEPA grounding (planned `kwm_jepa`):** will attach `L_obs`, `L_roll_obs`, and `L_rdmreg` on top of the same `FilterRollout` from `KWMBase._run_filter_losses`.

`kwm_rec` trains through the shared loop in `kwm/train.py`:

```
uv run python -m kwm.train experiment=kwm_rec_pusht data.use_cache=true model.load_encoder=false model.loss.tau=0.02
```

## Data

- Push-T trajectories with frames, actions and agent state. For the DINO-WM comparison, use DINO-WM's released dataset and split (see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md)).
- Observation tokens come from the feature cache, not from running the encoder in the loop.
- Actions are grouped into chunks; one K step per chunk.

## Settings still to choose

d, N_k, N_s, Slot Attention iterations, free-bits value per slot (starting values in the method overview), λ_roll and its horizon schedule, input-noise scale, PCA size, L_prop scale, variance-floor threshold τ (must match the token normalization), window length, chunk size.

## What to log every run

Each loss term separately; KL before and after the free-bits clip, per slot; option usage per group; entropy of π̂ and π; active slots and slot duplication; fold sensitivity; std of Z and of the knowledge tokens; effective rank of K; readout attention entropy. The thresholds for these are in [diagnostics.md](diagnostics.md).
