# Training

Training runs over single episodes with backpropagation through a window of a few dozen steps. This doc covers the objective, how each term is computed, and the loop.

## Objective

$$
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{roll}\,\mathcal{L}_{roll} + \lambda_{dyn}\,\mathcal{L}_{dyn} + \lambda_{rep}\,\mathcal{L}_{rep} + \lambda_{prop}\,\mathcal{L}_{prop} + \lambda_{var}\,\mathcal{L}_{var}
$$

| Term | Computed as | Trains | Weight to start |
| --- | --- | --- | --- |
| L_rec | MSE(D(Kₜ₊₁), target(Oₜ₊₁)) on M sampled patches | D, C, R, and P through K_d | 1 |
| L_roll | min over N rollouts of the decoder loss along an imagined horizon | P, D | per run, low |
| L_dyn | KL(sg(π) ‖ π̂), per group, summed over groups and tokens | P | 0.5 |
| L_rep | KL(π ‖ sg(π̂)) | C, R | 0.1 |
| L_prop | MSE(proprio head(K), measured agent state) | heads, K | 1 |
| L_var | mean of relu(τ − std) per dimension, for Z and K_d, per token, across the batch | R, P | 1 |

**One rule.** Learned quantities (Z, K) can be inputs, but at least one target must be fixed. O is that target. Never add a loss whose target is Z or K without a stop-gradient and a fixed anchor.

### KL details

- Computed once per step and used twice with the stop-gradient on opposite sides.
- **Free bits.** The KL summed over tokens is clipped below 1 nat per step: `max(kl, free_bits)`. Apply the clip to each of L_dyn and L_rep, as DreamerV3 does.
- Whether to apply the 1% uniform mix inside the KL is open; DreamerV3 does, and it prevents spikes when C picks an option P gave near-zero probability.
- An EMA copy of C as P's target is the fallback if balancing is not stable.

### L_roll details

From the same C state, imagine N open-loop rollouts with P sampling K_s from π̂. Decode each along the horizon and compare against the real observations. Only the closest rollout's loss is backpropagated. Run it every few steps. The horizon grows during training. Guard against stale samples with a small loss on all samples, or by watching the entropy of π̂.

There is no plain decoder loss on a single imagined state. It would punish P whenever it sampled a branch the data did not take.

## Loop

```
K_d ← learned initial values; π̂ ← P.prior(K_d)
K_s, π ← C(K_d, π̂, O₀)                     # first step, KL applies
for t in window:
    K_d', π̂' ← P(K_d + noise, K_s, a_t)     # predict
    K_s', π' ← C(K_d', π̂', O_{t+1})         # correct
    losses += L_rec(D(K_d', K_s'), O_{t+1}) + KL terms(π', π̂') + L_prop + L_var
    every k steps: losses += λ_roll · L_roll from (K_d', K_s')
    K_d, K_s ← K_d', K_s'
backprop through the window; carry K detached into the next window of the same episode
```

## Data

- Push-T trajectories with frames, actions and agent state. For the DINO-WM comparison, use DINO-WM's released dataset and split (see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md)).
- Observation tokens come from the feature cache, not from running the encoder in the loop.
- Actions are grouped into chunks; one K step per chunk.

## Settings still to choose

d, N_k within 4–8, free-bits value, λ_roll and its horizon schedule, input-noise scale, PCA size, L_prop scale, variance-floor threshold τ (must match the K_d normalization), window length, chunk size.

## What to log every run

Each loss term separately; KL before and after the free-bits clip; option usage per group; entropy of π̂ and π; std of Z and K_d; effective rank of K_d; readout attention entropy. The thresholds for these are in [diagnostics.md](diagnostics.md).
