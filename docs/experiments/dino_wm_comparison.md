# Proposal: DINO-WM comparison on Push-T

Status: **draft for Andrew's review.** Decisions marked **Decide** need a call before the first run. Numbers marked *(verify)* are recalled from the DINO-WM paper (Zhou et al., 2024, arXiv:2411.04983) and its released code and were not re-checked against them while writing this; confirm them before quoting results.

## The claim being tested

On fully observed Push-T, with the same frozen encoder, the same data and the same planner budget, K-WM plans at least as well as DINO-WM. The interesting result is not a small gain here, where DINO-WM is already strong, but matching it with a far smaller state (N_k tokens instead of 256 patch tokens) and then pulling ahead once the scene is partly hidden. Push-T is the parity check; the occlusion variant below is where the method should show its benefit.

## Proposal

### 1. Dataset

- **Use DINO-WM's released Push-T dataset and its train/validation split**, unchanged. About 18.5k trajectories *(verify)*, with frames, actions and agent state.
- **Same frameskip.** DINO-WM uses a frameskip of 5 on Push-T *(verify)*; K-WM uses an action chunk of 5, so one K step matches one DINO-WM prediction step.
- **Same encoder and resolution.** DINOv2 ViT-S/14 patch tokens at 224×224, cached once and shared by both models where possible.
- **History.** DINO-WM conditions on a short frame history *(verify the Push-T value)*. K-WM gets a burn-in of the same number of frames, so neither sees more context.

### 2. Success metric

- **Primary: DINO-WM's own Push-T success criterion.** The episode succeeds if the T block's final position and orientation are within DINO-WM's thresholds of the goal state *(verify the exact thresholds in their eval code)*. This is computed from simulator state, not features, so neither model's cost function can game it.
- **Goals: DINO-WM's evaluation protocol.** Goal states taken from held-out trajectories a fixed number of steps ahead of the start, 25 environment steps in their setup *(verify)*, 50 goals *(verify)*. Use their seeds and goal list if released, so DINO-WM numbers are directly comparable to the paper.
- **Secondary metrics**, reported alongside but not used to rank:
  - Final state error (position in pixels, angle in degrees), as a continuous version of success.
  - Open-loop rollout error against horizon on validation episodes (see [../subsystems/diagnostics.md](../subsystems/diagnostics.md)), decoded features against real features for K-WM, predicted features against real features for DINO-WM.
  - Wall-clock time per planning step on one stated GPU.
- **Statistics.** 3 training seeds per model, each evaluated on all goals. Report mean and a 95% bootstrap interval over goals and seeds.

### 3. Planning budget

DINO-WM and K-WM differ in what one model call costs (a ViT over 256 patch tokens × history vs a transformer over N_k tokens) and K-WM scores each candidate over N worlds. Matching only one thing would let either side claim the comparison was unfair, so the proposal is to match the search and report the compute.

- **Matched: the search.** Same planner (CEM), same candidates per iteration, elites, iterations and horizon in chunks, and MPC replanning every chunk. Take the values from DINO-WM's Push-T MPC config *(verify; recalled as 300 candidates, top 30, horizon 5)*.
- **Reported: compute.** Model forward passes and wall-clock per planning step for both.
- **K-WM at N = 1 and N = 4 worlds.** N = 1 has the same number of model rollouts as DINO-WM. N = 4 shows what sampled worlds buy at 4× rollouts.
- **Both open-loop and MPC**, since DINO-WM reports both *(verify)* and open-loop success isolates model accuracy from replanning.

**Conflict to resolve:** the overview's starting CEM setting is 4 iterations, while DINO-WM's Push-T CEM uses many more optimization steps *(verify the count)*. For the comparison, use DINO-WM's count for both models and keep 4 as K-WM's cheaper setting in a separate row.

### 4. Baselines and ablations

| Row | What it is | Question it answers |
| --- | --- | --- |
| DINO-WM, released checkpoint | Their model, their planner config | Does our eval reproduce their reported number? |
| DINO-WM, retrained by us | Same data, our seeds | Variance of the baseline |
| K-WM, full | As in the overview | Main result |
| K-WM, deterministic | K_s removed (G = 0), no KL | Does the stochastic part matter on Push-T? |
| K-WM, C writes K_d | Unpriced correction | Does the "C writes only K_s" rule matter? |
| K-WM, no L_roll | Best-of-N rollout loss off | Is the rollout loss needed for planning? |
| K-WM, N = 1 vs 4, β = 0 vs > 0 | Planner settings | What do sampled worlds and risk aversion buy? |
| K-WM, N_k = 4 vs 8 | State size | How small can K be? |

The first row comes first: if our harness cannot reproduce DINO-WM's published Push-T success with their checkpoint, nothing else is comparable.

### 5. Beyond fully observed Push-T

Fully observed Push-T does not exercise object permanence, which is K's main claimed advantage over a per-frame patch state.

- **Occluded Push-T.** Same dataset and goals, with an occluder drawn over part of the board for a stretch of each episode, at evaluation and optionally in training. DINO-WM can be run on the same frames with its released checkpoint, so no new baseline training is needed for a first look.
- **DINO-WM's other environments** with released checkpoints (PointMaze, Wall and the deformable tasks *(verify which have checkpoints)*). Wall is the most likely to need memory of something not currently visible.

## Order of work

1. Reproduce DINO-WM's Push-T number with their checkpoint and our eval harness.
2. Build the feature cache from their dataset.
3. Train K-WM full and deterministic, 1 seed each, and run the rollout-error diagnostic before any planning.
4. Plan with both at the matched budget; then fill in seeds and ablations.
5. Occluded Push-T.

## Open questions for Andrew

1. **Success metric.** Is DINO-WM's state-threshold success the headline number, with final state error as secondary? Or should the headline be a continuous error so small differences show?
2. **Budget matching.** Is "match the search, report compute" acceptable, or do you want a matched wall-clock row too (each model gets the same seconds per planning step)?
3. **CEM iterations.** Adopt DINO-WM's iteration count for K-WM in the comparison, keeping 4 as a separate cheap row?
4. **Goal cost.** K-WM's cost decodes 64 patches; DINO-WM compares all patch features directly *(verify)*. Keep 64 for K-WM, or use all 256 for parity in the main row?
5. **Retraining DINO-WM.** Worth the compute to retrain it with our seeds, or is the released checkpoint enough?
6. **Occlusion scenario.** Is occluded Push-T the right second test, or do you prefer one of DINO-WM's other environments because checkpoints already exist?
7. **Compute.** Which GPU should wall-clock be reported on?
