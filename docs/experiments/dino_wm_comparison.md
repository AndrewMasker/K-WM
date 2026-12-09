# Proposal: DINO-WM comparison on Push-T

Status: **draft for Andrew's review.** Decisions marked **Decide** need a call before the first run.

**Sources.** DINO-WM paper: Zhou, Pan, LeCun and Pinto, *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, [arXiv:2411.04983](https://arxiv.org/abs/2411.04983) v2, cited by section and table. Released code: [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) at commit `0a9492f`, cited by file and line. Where the paper and the code disagree, both are given.

## The claim being tested

On fully observed Push-T, with the same frozen encoder, the same data and the same search, K-WM plans at least as well as DINO-WM. A small gain is not the interesting result here, because DINO-WM is already at 0.90. The interesting result is matching it with a much smaller state (N_k = 64 tokens instead of 3 frames × 196 patch tokens of 384 dimensions), then pulling ahead once part of the scene is hidden. Push-T is the parity check, and the occlusion variant below is where the method should show its benefit.

## What DINO-WM does on Push-T

### Data and model

| Item | Value | Source |
| --- | --- | --- |
| Dataset | 18,500 trajectories, made by replaying the released expert trajectories of Chi et al. (2024) with varying noise | Paper A.1.d, Table 11 |
| Trajectory length | 100–300 steps | Paper Table 11 |
| Train/val split | Dataset `pusht_noise`, which arrives already split into `train/` and `val/`. DINO-WM's config has `split_ratio: 0.9`, but its Push-T loader never reads it | `conf/env/pusht.yaml`; `datasets/pusht_dset.py` |
| Frameskip | 5: one model step covers 5 env actions, fed as one 10-dim action | Paper Table 11; `conf/train.yaml:45` |
| History | 3 frames (`num_hist: 3`), predicting 1 | Paper Table 11; `conf/train.yaml:58–59` |
| Image size | Frames are cropped to 224 (`img_size: 224`), then resized to 196 inside the world model before DINOv2, so each frame is 14×14 = 196 patches. This is why paper A.9 says 196×196. The released checkpoint only accepts 196 patches (see [../subsystems/dino_wm_baseline.md](../subsystems/dino_wm_baseline.md)) | `conf/train.yaml:44`; `models/visual_world_model.py:57–63`; paper A.9 |
| Encoder | DINOv2 ViT-S/14 patch tokens, frozen | Paper §3.1.1 |
| Predictor | ViT, depth 6, 16 heads, MLP 2048, about 19M parameters, with a frame-causal mask | Paper A.9, A.4.2 |
| Proprioception | Agent position and velocity (4 dims), encoded to 10 dims and concatenated to each patch token. It is also part of the planning cost | `conf/train.yaml:5–6, 55`; `datasets/pusht_dset.py`; `planning/objectives.py` |

### Evaluation

| Item | Value | Source |
| --- | --- | --- |
| Goals | Taken from the validation split. A random segment of 5 × 5 + 1 = 26 frames is replayed in the simulator, the first state is the start and the last state is the goal, so the goal is reachable in 25 env steps | `plan.py:233–262`; `conf/plan_pusht.yaml:31–32` (`goal_source: 'dset'`, `goal_H: 5`); paper §4.1 |
| Number of goals | 50 (`n_evals: 50`) | `conf/plan_pusht.yaml:30`; paper §4.3 |
| Seeds | Global seed 99, and per-episode env seeds 99·n + 1 for n = 0..49. One planning run per model in the paper; no repeat over seeds is reported | `conf/plan_pusht.yaml:29`; `plan.py:132, 446` |
| **Success** | Euclidean norm over (agent x, agent y, T x, T y) between goal and final state below 20, **and** T angle error below π/9 (20°). Coordinates are simulator units on a 512×512 board | `env/pusht/pusht_wrapper.py:57–71` |
| Also logged | Full state distance, and visual and proprio distances between final and goal observations | `env/pusht/pusht_wrapper.py:67`; `planning/evaluator.py:169–173` |

The success check includes the **agent's** position, so a goal image also fixes where the pusher must end up. The overview already lists this as a weakness of image goals. DINO-WM is scored the same way, so it is not a disadvantage for K-WM in this comparison.

### Planner

| Item | Value | Source |
| --- | --- | --- |
| Planner | CEM inside MPC (`mpc_cem`) | `conf/plan_pusht.yaml:43–55` |
| Candidates per iteration | 300 | `conf/plan_pusht.yaml:51` |
| Elites | 30 | `conf/plan_pusht.yaml:50` |
| CEM iterations | 30 (`opt_steps`) | `conf/plan_pusht.yaml:53` |
| Horizon | 5 model steps = 25 env steps | `conf/plan_pusht.yaml:49` |
| Executed per replan | 5 model steps, which is the whole plan. The unexecuted remainder (empty here) warm-starts the next plan | `conf/plan_pusht.yaml:46`; `planning/mpc.py:92–94` |
| Replans | `max_iter: null`, so no cap: MPC keeps replanning until every episode has succeeded | `conf/plan_pusht.yaml:45`; `planning/mpc.py:41, 85` |
| MPC success | Sticky. An episode counts as a success if it met the criterion after **any** replan | `planning/mpc.py:109–115` |
| Cost | MSE averaged over all patch features of the **last** predicted frame against the goal frame's features, plus α = 1 times the MSE on the proprio embedding | `planning/objectives.py` (`objective_fn_last`); `conf/plan_pusht.yaml:37–41`; paper Eq. 4 |

### Reported results

| Push-T result | Value | Source |
| --- | --- | --- |
| DINO-WM, MPC | 0.90 | Paper Table 1, Table 8 |
| DINO-WM, CEM open-loop | 0.86 | Paper Table 8 |
| DINO-WM, gradient descent planner | 0.28 | Paper Table 8 |
| DINO-WM, full 18,500 trajectories (data-scaling table) | 0.92. This differs from the 0.90 in Tables 1 and 8, which suggests about ±0.02 run-to-run spread on 50 goals | Paper Table 5 |
| Baselines | IRIS 0.32, DreamerV3 0.30, TD-MPC2 0.00 | Paper Table 1 |
| Other encoders | R3M 0.42, ResNet 0.20, DINO CLS 0.44 | Paper Table 2 |
| Planning time | About 53 s per plan for CEM 100 × 10 on an A6000. Not given for Push-T or for 300 × 30 | Paper Table 10 |

**Uncapped replanning matters.** With no replan limit and success counted at any replan, the MPC 0.90 is "reached the goal at some point within an unlimited number of 25-step replans". From the code it is unclear what actually ended the published runs. Our comparison has to fix a replan budget and apply it to both models.

## Proposal

### 1. Dataset

- Use DINO-WM's `pusht_noise` dataset and its `train/` and `val/` split unchanged.
- One K step per 5 env actions, matching their frameskip, so the action chunk is 5 × 2 = 10 dims.
- DINOv2 ViT-S/14 patch tokens at 196×196 (14×14 = 196 patches, matching DINO-WM's resize), cached once (see [../subsystems/perception.md](../subsystems/perception.md)).
- K-WM gets a 3-frame burn-in, so it sees the same context as DINO-WM's `num_hist: 3`.
- K-WM's L_prop uses the same agent-position signal that DINO-WM feeds as proprio, so neither model gets extra supervision.

### 2. Success metric

- **Two primary metrics (decided), both from DINO-WM's `eval_state`, reused verbatim.** Both are computed from simulator state, so neither model's cost can game them.
  - **Success rate:** position norm < 20 over agent and T, and angle < π/9. This is directly comparable to DINO-WM's published numbers.
  - **Final state distance** (`state_dist`): the norm between final and goal state, averaged over episodes. It is continuous, so it shows a model getting closer even when neither clears the threshold.
- **Goals: DINO-WM's protocol.** 50 goals from the validation split at `goal_H = 5` (25 env steps), with their seeds (99, and env seeds 99·n + 1), so the DINO-WM row can be checked against the paper's 0.90.
- **Two budgets, both reported:**
  - **Open-loop:** one 5-step plan, executed fully. Paper value for DINO-WM: 0.86.
  - **MPC with a fixed cap**, proposed at 4 replans (100 env steps), with success counted at any replan as in their code. **Decide** the cap. The uncapped setting is not comparable across models.
- **Secondary:** position and angle error separately, the open-loop rollout error against horizon ([../subsystems/diagnostics.md](../subsystems/diagnostics.md)), and wall-clock per plan on one named GPU.
- **Statistics.** 50 goals gives a standard error of about 0.04 near 0.9. Use 3 training seeds per model and 3 goal sets (seed 99 plus two others) per model, and report the mean with a 95% bootstrap interval over goals and seeds. Matching to within about ±0.05 should be called parity.

### 3. Planning budget

DINO-WM and K-WM differ in what one model call costs. One is a ViT over 3 × 196 patch tokens and the other is a transformer over N_k tokens. K-WM also scores each candidate over N worlds. The comparison matches the search settings, not the compute.

- **Matched search (decided).** Fairness comes from identical search settings, not from equal compute. Both models use the same CEM: 300 candidates, 30 elites, horizon 5, var_scale 1, under the same open-loop and capped-MPC protocols.
- **Two iteration counts, both run for both models (decided):**
  - **30 iterations**, DINO-WM's Push-T setting (`conf/plan_pusht.yaml:53`) and K-WM's default. This is the main result.
  - **4 iterations**, K-WM's earlier default, kept as an ablation of a small search budget.
- **Worlds:** K-WM at N = 1, which has the same number of rollouts as DINO-WM (300 × 30 × 5 = 45,000 model steps per plan at 30 iterations, 6,000 at 4), and at N = 4 (4× those).
- **Cost:** DINO-WM's cost uses all patches of the final frame plus α = 1 times proprio. For parity, the main K-WM row decodes all 196 patches with D and adds the proprio head's prediction against the goal's agent position at α = 1. The overview's 64-patch, image-only cost becomes an ablation.
- **Speed is a side note.** Model forward passes and wall-clock per plan are logged for both. Mention them only if K-WM turns out to be faster; they are not part of the comparison.

### 4. Baselines and ablations

| Row | What it is | Question it answers |
| --- | --- | --- |
| DINO-WM, released Push-T checkpoint | Their model, their planner config, our capped protocol | Does our harness reproduce 0.86 open-loop and about 0.90 MPC? |
| DINO-WM, retrained by us | Same data, 3 seeds | Spread of the baseline (the paper itself shows 0.90 and 0.92) |
| **K-WM-Patch (`kwm_patch`)** | Shared `kwm_core` filter + observation reconstruction (decoder D + `ProprioReadout`), matched search and cost | Main observation-reconstruction K-WM result |
| **K-WM-Lp (`kwm_lp`)** | Exact same `kwm_core` filter, cached DINOv2 tokens + proprio inputs, and optimizer + stateless multimodal RDMReg target encoder E(**O**) and head H (no `ProprioReadout`, `l_prop = l_roll_prop = 0`) | How does decoder-free $L_p$ distribution-matched grounding compare against semi-generative observation reconstruction? |
| `kwm_patch` (`l_prop = 0`) & `kwm_lp` (`l_prop > 0`) | Disable `ProprioReadout` in `kwm_patch`; add auxiliary `ProprioReadout` in `kwm_lp` | Isolates the effect of explicit proprioception reconstruction in both variants |
| `kwm_patch`, no open-loop rollout loss | `loss.rollout_steps = 0` | Is Stage 2 open-loop supervision needed for planning? |
| `kwm_patch`, 64-patch image-only cost | Subset visual cost without proprio | How much does the cheaper planning cost lose? |
| `kwm_patch` / `kwm_lp`, `n_K = 16, 32, 64, 196` | State size; 196 matches one frame of DINO-WM's patch grid | How small can K be before pose accuracy drops? |
| `kwm_lp` follow-ups (separate experiments) | End-to-end pixel ViT, sparse K, or dense Gaussian (`p = 2`) vs. sparse Rectified Laplace (`p = 1`) | What do $L_p$-specific architecture/geometry choices add beyond the like-for-like comparison? |
| Future stochastic extension ([../stochastic_extension.md](../stochastic_extension.md)) | Adds sample slots Q, categorical samples S, fold model F, and multi-world planning | What do samples and branching buy under occlusion or uncertain contacts? |

The first row comes first. If our harness cannot reproduce DINO-WM's numbers with their checkpoint, nothing else is comparable.

### 5. Beyond fully observed Push-T

Fully observed Push-T does not test object permanence or resistance to visual distractors.

- **Occluded Push-T.** Same dataset and goals, with an occluder over part of the board for a stretch of each episode at evaluation, and optionally in training. DINO-WM's released checkpoint can be run on the same frames, so a first look needs no new baseline training.
- **Distractor Push-T.** Add unpredictable background clutter/textures to test where frozen patch decoding (`kwm_patch`) wastes capacity while learned $L_p$ targets (`kwm_lp`) should pull ahead.
- **DINO-WM's other environments.** Paper Table 1 and Table 11 list PointMaze (2,000 trajectories, 0.98), Wall (1,920 trajectories, 0.96), Reacher (3,000 trajectories, 0.92), and Rope and Granular (1,000 trajectories each, scored by Chamfer distance). Wall is the most likely to need memory of something not currently in view. Which of these have released checkpoints is still to be checked in the repo README.

## Order of work

1. Reproduce DINO-WM's Push-T numbers with their checkpoint, using our capped-MPC harness.
2. Build the feature cache from `pusht_noise`.
3. Wire belief-based CEM planning (`encode_goal` / `goal_cost`) and train `kwm_patch` (1 seed first) to establish the patch-decoding baseline and diagnostics.
4. Implement `kwm_lp` on the same cached DINOv2 tokens and compare directly against `kwm_patch` at 30 and 4 CEM iterations, then fill in seeds and ablations.
5. Occluded and distractor Push-T.

## Decided

- **Budget matching:** match the search settings; speed is only a side note if K-WM is faster (Andrew, 2026-11-28).
- **CEM iterations:** run both methods at 30 and both at 4 (Andrew, 2026-11-28). K-WM's default raised to 30 to match DINO-WM (Andrew, 2026-11-28), so the 4-iteration runs become the ablation.
- **Metrics:** success rate and final state distance are both primary (Andrew, 2026-11-28).

## Open questions for Andrew

1. **MPC cap.** DINO-WM's default replans with no limit until success. Is a cap of 4 replans (100 env steps) right, or do you want a different budget? Report open-loop alongside it either way?
2. **Cost parity.** Is it acceptable for K-WM's main row to use the proprio head in the cost, like DINO-WM's α = 1 proprio term, with the overview's image-only cost as an ablation?
3. **Retraining DINO-WM.** Worth the compute for 3 seeds, or is the released checkpoint enough?
4. **Second test.** Is occluded Push-T the right next scenario, or should it be Wall, where DINO-WM already has numbers?
5. **Compute.** Which GPU should the speed side note be measured on?
