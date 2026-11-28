# Diagnostics

What to measure to know whether the model works, and what each failure looks like. Every item here should be a logged metric or a script, not a one-off notebook.

## Rollout error against horizon (first diagnostic)

From the real-loop belief on held-out episodes, roll P and F open-loop for H steps with the real actions, samples drawn from π̂, decode each imagined state with D, and compare with the real observations.

- Plot error against horizon 1..H.
- With several samples per start, plot both the best sample and the average.
- Small best with large average: P has found the real branches. Both large: it has not.
- Baselines on the same plot: predicting the mean observation token, and predicting "nothing changes" (the last real observation).

## Collapse

| Signal | Means |
| --- | --- |
| Readout attention entropy near log(# observation tokens) | R's keys went uniform |
| Per-dimension std of Z or of the knowledge tokens toward zero | Constant perception or knowledge tokens |
| Effective rank of K (RankMe) shrinking | K uses a few directions |
| L_rec stuck near the mean-token baseline | D learned the background and nothing else |

## The samples

| Signal | Likely cause | Response |
| --- | --- | --- |
| KL at the free-bits floor, L_rec high | C copies P and ignores O | Lower KL weights or raise free bits |
| KL high, open-loop rollouts poor | C encodes detail P cannot predict | Raise λ_rep a little |
| Most groups use 1–2 of their n_c options | Samples effectively deterministic | Fewer, wider groups |
| Every slot active every step (π differs from π̂ or is not sharp) | N_s too small | Add slots; idle slots are expected and make this safe |
| Slots with nearly identical probabilities across a batch | Slot collapse: they bound to the same part of K̂ | More Slot Attention iterations; check the slot Gaussian's spread |
| One K̂ folded with different samples decodes nearly the same | F ignores its samples, so rollouts stop branching | Check F's residual init and depth; confirm one F serves both loops |
| π̂ entropy spread on the pusher | P is unsure of something predictable | Check action conditioning |
| π̂ entropy sharp at contacts | P is not branching | Check L_roll and the best-of-N setup |

## What K spends capacity on

- **Error map.** L_rec per patch, averaged over a batch, drawn on the image. Remaining error should sit on hard, task-relevant regions.
- **Probes.** Linear, stop-gradient readouts of T-block pose and pusher pose. L_rec falling while probes do not improve means capacity is going to the wrong things.
- **KL in static scenes.** Samples paying KL every step while nothing moves means C encodes noise. Lower L_rec's weight relative to the KL, or cut the PCA further.

## Rollout stability

| Risk | Watch |
| --- | --- |
| Scale drift | Token norms against rollout length, after P and after F |
| Drift in static quantities | Probes of slow properties (e.g. friction, if varied) along open-loop rollouts |
| Planner exploitation | Imagined cost of the chosen plan against the real cost after executing it |

## Uncertainty over time (occlusion test)

Under occlusion the belief may lock onto one guess. Hide the T block for k steps in held-out episodes, then measure π's entropy for the slots that bound to it and the probe error when it reappears. After the fold, a confident pick and a lucky draw look the same, so a belief that locked onto one guess shows up as low entropy with high probe error. This is the test for the overview's open question on whether uncertainty survives more than one step.
