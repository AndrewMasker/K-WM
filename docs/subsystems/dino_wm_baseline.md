# DINO-WM baseline

This is the baseline K-WM is compared against on Push-T. The code lives in `kwm/models/dino_wm/`. It is a port of [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) at commit `0a9492f`, which is MIT-licensed; the licence is kept in `kwm/models/dino_wm/LICENSE_DINO_WM`. Paper: Zhou, Pan, LeCun and Pinto, [arXiv:2411.04983](https://arxiv.org/abs/2411.04983) v2. The comparison itself is in [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

Facts below are taken from the released code, cited by file. Where the paper says something different, the code wins, because the code produced the checkpoint.

## In one paragraph

DINO-WM has no learned belief. Its state is the last 3 frames of frozen DINOv2 patch tokens, with a proprio embedding and an action embedding concatenated onto every patch. A ViT with a frame-causal mask reads those frames and predicts the next frame's tokens. It is trained by teacher forcing with an MSE loss in feature space. It plans with CEM by rolling the predictor forward and comparing the last imagined frame with the goal frame's features. When a real observation arrives, it simply replaces the prediction.

## State: one frame of tokens

| Part | Shape per frame | Source |
| --- | --- | --- |
| Visual | 196 × 384 | Frozen DINOv2 ViT-S/14, `x_norm_patchtokens` (`models/dino.py`) |
| Proprio embedding | 10, copied onto all 196 patches | Conv1d(4 → 10, kernel 1) of the normalized proprio (`models/proprio.py`) |
| Action embedding | 10, copied onto all 196 patches | Conv1d(10 → 10, kernel 1) of the normalized action chunk |
| **Token** | **196 × 404** | Concatenated along the feature axis (`concat_dim: 1`, `conf/train.yaml`) |

The state holds up to `history = 3` such frames, so at most 588 tokens of width 404. The action slot of frame t holds aₜ, the action taken after seeing frame t.

### Why 196 patches and not 256

The dataset transform resizes and centre-crops frames to 224 × 224 (`datasets/img_transforms.py`). The world model then resizes them again, to (224 // 16) × 14 = 196 pixels, before DINOv2 sees them (`models/visual_world_model.py:57–63`). The 16 is the VQ-VAE decoder's upsampling factor: DINO-WM wants a 14 × 14 grid that the decoder can upsample 16× back to 224. This is why the paper's A.9 says 196 × 196 while `conf/train.yaml` says `img_size: 224`.

Consequence: **the released checkpoint only accepts 196 patches per frame**, because the predictor's positional embedding has exactly 3 × 196 positions. Features encoded at 224 × 224 (256 patches), as the method overview plans for K-WM, cannot be fed to it. Cache DINO-WM's features with its own pipeline: `preprocess_frames` (`kwm/data/pusht.py`) and then `DinoV2Encoder`; `python -m kwm.data.cache` does both.

### Normalization

| Input | How it is normalized | Source |
| --- | --- | --- |
| Pixels | Scaled to [0, 1], then mean 0.5 and std 0.5, so [-1, 1]. Not DINOv2's ImageNet statistics | `datasets/img_transforms.py` |
| Actions | Divided by 100 (`action_scale`), then z-scored per dimension with fixed statistics | `datasets/pusht_dset.py:13–18` |
| Proprio | z-scored with fixed statistics | Same file |

The statistics are copied into `PUSHT_STATS` in `kwm/data/pusht.py`. Push-T proprio is 4 numbers (agent x, y, vx, vy) and the state is 7 (agent x, y, T x, T y, T angle, agent vx, vy), with `with_velocity: true`.

### Frameskip

One model step covers 5 env steps. The five 2-D pusher actions of a step are concatenated into one 10-dim action, and frames and proprio are taken only at every 5th env step (`datasets/traj_dset.py:107`).

## Predictor

A ViT over the flat sequence of `t × 196` tokens, t ≤ 3 (`models/vit.py`, settings from `conf/predictor/vit.yaml` and `train.py:243–265`).

| Setting | Value |
| --- | --- |
| Width | 404 |
| Depth | 6 |
| Heads | 16, each 64 wide, so attention runs at 1,024 wide, wider than the tokens |
| MLP | 2,048 |
| Dropout | 0.1 in attention and MLP, 0 on the embeddings |
| Positional embedding | One learned table over all 3 × 196 positions, so it encodes both patch position and history slot |
| Mask | Frame-causal: a token sees every token of its own frame and of earlier frames, never of later ones |
| Parameters | About 19.9M (paper A.9 says about 19M) |

Output frame i is trained to equal input frame i + 1. That is why the mask has to be causal over frames: otherwise frame i could see its own target.

## Training

| Item | Value | Source |
| --- | --- | --- |
| Window | history + 1 = 4 frames, 5 env steps apart | `conf/train.yaml` (`num_hist: 3`, `num_pred: 1`) |
| Loss | `z_loss`: MSE between the predictor's outputs for frames 0..2 and the encoded frames 1..3, over the visual and proprio dims. The action dims are left out. Targets are detached | `models/visual_world_model.py:207–247` |
| Logged also | `z_visual_loss`, `z_proprio_loss` | Same |
| Trained | Predictor, action encoder and proprio encoder. DINOv2 is frozen | `conf/train.yaml` (`train_encoder: False`) |
| Optimizers | AdamW at 5e-4 for the predictor, and a second AdamW at 5e-4 for the action and proprio encoders together | `train.py:308–332` |
| Batch and length | Batch 32, 100 epochs | `conf/train.yaml` |

Two points matter for K-WM's design:

- **Part of the target is learned.** The visual part of the target is frozen DINOv2 features, but the proprio part comes from the trained proprio encoder. It is detached, but it is not fixed in the way K-WM's grounding target O is. Collapse is limited to those 10 of the 394 target dims.
- **The pixel decoder doesn't matter here.** DINO-WM also trains a VQ-VAE decoder, but only on detached features and only for visualization. It does not affect the predictor or planning, so the port leaves it out.

## Behind the WorldModel interface

`DinoWM` (`model.py`) has the same five methods as K-WM. Its belief is a `DinoWMBelief` holding the frames z, shaped (B, t, 196, 404) with t ≤ 3.

| Method | What it does for DINO-WM |
| --- | --- |
| `init_belief(obs)` | Encodes 1 to 3 observed frames. Their action slots start at zero |
| `predict(belief, action)` | Writes the 10-dim action into the last frame's action slot, runs the predictor on the last 3 frames, appends the predicted frame, keeps the last 3. Deterministic, so there is no noise argument |
| `correct(belief, obs)` | Overwrites the predicted last frame with the encoded real observation, keeping earlier frames. DINO-WM itself never does this (see MPC below); it is here so DINO-WM can run in a K-WM-style filtering loop, for example for rollout diagnostics |
| `decode(belief)` | Returns the last frame's predicted features: visual (196 × 384) and proprio embedding (10). Planning compares features, not pixels |
| `loss(batch)` | The teacher-forced `z_loss`. Returns the loss and its parts |

Observations are dicts with `"visual"` and `"proprio"`. `"visual"` can be raw images (B, t, 3, 224, 224) in [-1, 1], which runs the encoder, or cached tokens (B, t, 196, 384). `rollout(obs_0, actions)` is DINO-WM's own open-loop rollout and gives the same result as calling `predict` step by step.

Every model setting and its default is in `DinoWMConfig` (`kwm/models/dino_wm/config.py`), and the planner's in `CEMConfig` in the same file. `configs/model/dino_wm.yaml` only links the model to the data config (frameskip, patch count, widths), and Hydra checks every key and type against the dataclass, so `model.dpeth=4` fails at startup instead of being ignored. `DinoWM.from_config` runs the same check when called directly.

## Planner

`planning.py` holds DINO-WM's own planner, kept beside the model so the baseline can be reproduced exactly (`planning/cem.py`, `planning/mpc.py`, `planning/objectives.py`, settings from `conf/plan_pusht.yaml`). The matched comparison is meant to run both methods through one shared planner, which is not written yet (see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md)).

| Item | Value |
| --- | --- |
| Search space | Normalized actions, shape (5, 10). Mean starts at 0, std at `var_scale = 1`, or warm-started from the rest of the last plan |
| Per iteration | 300 samples, the first forced to the current mean. Refit mean and unbiased std to the best 30. No smoothing between iterations, and no clamping |
| Iterations | 30 |
| Rollout start | One frame: the current observation only, even though training used 3 |
| Cost | MSE between the last imagined frame's patch features and the goal frame's, over all patches and dims, plus α = 1 times the MSE between the predicted and goal proprio **embeddings** |
| Batch | Each goal is optimized on its own, with its 300 candidates rolled out in parallel |
| MPC | Execute the first 5 steps (the whole plan), re-encode the new observation as a fresh one-frame belief, and plan again. Success is sticky. An episode that has succeeded gets zero actions from then on |
| Replan cap | None in DINO-WM (`max_iter: null`). `plan_mpc` takes `max_replans`. The comparison proposes 4 |

**DINO-WM stops early by checking the simulator.** After every CEM iteration, DINO-WM's evaluator runs the current mean in the real environment and stops optimizing once every episode succeeds (`planning/cem.py:113–121`). That uses ground truth during planning. The port offers it as the optional `early_stop` callback, off by default. Turn it on only to reproduce DINO-WM's own numbers exactly.

`plan_mpc` needs an environment with two methods, `execute(actions)` and `success()`. The plan suite (`kwm/suites/plan.py`, with its helpers in `kwm/suites/common.py`) provides one over the Push-T simulator in `kwm/envs/pusht.py`.

## Running it

Everything below runs from the repository root. The [Push-T pipeline](#the-push-t-pipeline) section explains each piece.

**1. Set up the environment** (once). `uv sync` installs the package, its dependencies and pytest into `.venv`:

```bash
uv sync
uv run pytest            # about a minute on CPU; no downloads
```

**2. Download DINO-WM's data and checkpoint** from its [OSF project](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28):

```bash
uv run python -m kwm.download                    # checkpoint, then dataset
uv run python -m kwm.download --only checkpoint  # or --only dataset
uv run python -m kwm.download --list             # print OSF's file tree and exit
```

This puts the checkpoint at `checkpoints/pusht/model_latest.pth`, next to DINO-WM's `hydra.yaml` when OSF has one, and the dataset at `data/pusht_noise/{train,val}`. Both folders are git-ignored. The script finds files by name through OSF's public API, using the view-only key from DINO-WM's README, rather than by hard-coded ids:
- the dataset is a zip with `pusht_noise` in its name;
- the checkpoint is a `model_latest.pth` under a `pusht` path, either on its own or inside a checkpoints zip.

Files already in place are skipped, and an interrupted download resumes when you run it again. If OSF's layout turns out different, the script stops and lists every file it found. The zips are deleted after unzipping unless you pass `--keep-zip`. The dataset is large, so check your free disk space first.

The plan suite needs both downloads: the checkpoint for the model, and `data/pusht_noise/val` for the 50 goals. DINOv2 itself downloads from torch.hub the first time it is used.

To download by hand instead, unzip `pusht_noise.zip` so that `data/pusht_noise/train` and `data/pusht_noise/val` exist. Then put the Push-T checkpoint at `checkpoints/pusht/model_latest.pth`. DINO-WM's plan script expects it at `outputs/pusht/checkpoints/model_latest.pth` inside OSF's `checkpoints` folder.

**3. Reproduce DINO-WM's Push-T result** with its checkpoint. DINO-WM on Push-T (`experiment=dino_wm_pusht`) and the plan suite are the defaults, so no other arguments are needed. This needs a GPU: CEM rolls out 300 candidates × 30 iterations for each of 50 goals.

```bash
uv run python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth
```

This runs both modes and writes `results/dino_wm_pusht_plan_<time>.json`, plus a folder of the same name holding one small `.npz` per goal and mode (`goal07_mpc.npz`, about 6 KB each). Each file has the start and goal states, the executed actions, the state at every frame, and each replan's plan, so any episode can be replayed exactly or drawn without rerunning the planner; `kwm/suites/episodes.py` lists the keys and has `load_episode` and `replay`. Beside each `.npz` it also writes the viz suite's mp4 and PNG for that goal and mode (`goal07_mpc.mp4`, `goal07_mpc.png`; described under *Watching one goal* below); add `suite.visualize=false` to skip them. The paper reports 0.86 open-loop and 0.90 MPC (Table 8). To match DINO-WM's own setup exactly, add `suite.max_replans=null suite.sim_early_stop=true`. That removes the replan cap and turns on DINO-WM's simulator early stop, which is off by default because it uses ground truth. Use `suite.modes=[open_loop]` to run open-loop only.

**Watching one goal.** `suite=viz` plans a single goal and saves it as a video, instead of scoring all 50:

```bash
uv run python -m kwm.eval suite=viz suite.goal_index=7 model.checkpoint=checkpoints/pusht/model_latest.pth
```

It uses the plan suite's seed, goal sampling, planner and success test, so `goal_index=i` is goal i of the 50. For each mode in `suite.modes` (open-loop by default; `suite.modes=[open_loop,mpc]` for both) it writes an mp4 of the executed episode beside the goal image, with the step, replan and outcome in a header, a PNG of the start, final and goal frames, and the same `.npz` episode the plan suite saves. All three go in the folder next to the JSON, with the same names the plan suite gives goal i. One goal is a fiftieth of the plan suite's planning, so it is quick on a GPU.

**Watching it run.** The plan and viz suites report as they go: each setup stage with its duration, one status line per CEM plan (iteration, goal, best cost, the goals' mean cost so far, elapsed time and ETA), a line after each MPC replan with how many goals are solved, and the outcome with a per-goal strip (`✓` solved, `·` not). In a terminal the CEM line updates in place; redirected to a file it prints a line every 10 seconds instead.

**GPU memory and speed.** All hardware and execution knobs live under `perf.*` (see [../performance.md](../performance.md) and `kwm/config/schema.py`). By default on modern CUDA GPUs, runs use `bf16`, FlexAttention (`perf.attention=auto`), `torch.compile`, and batched goal rollouts (`perf.batch_goals=true`) capped by `perf.rollout_batch_size`. Lower `perf.rollout_batch_size` (e.g. `100`) if a smaller GPU runs out of memory, or raise it on a 24–80 GB GPU to pack multiple goals per forward pass; pass `perf.precision=fp32 perf.attention=explicit perf.compile=off perf.batch_goals=false` for the line-by-line DINO-WM reference path.

**4. Retrain DINO-WM** (optional), from video as DINO-WM does:

```bash
uv run python -m kwm.train
uv run python -m kwm.eval run=runs/dino_wm_pusht/<time>
```

A run folder holds `config.yaml`, `metrics.jsonl` and `checkpoints/last.pt` plus one checkpoint per epoch (see `kwm/runs.py`). `eval run=...` rebuilds the model from that folder's saved config. `model.*` and `data.*` overrides on the same command line are applied on top of it (for example `data.root=...` on another machine), while `perf.*` overrides apply directly to the runtime without touching the saved model config; choosing a different group such as `model=...` with `run=` is an error.

**Training from cached tokens.** The model accepts DINOv2 tokens in place of images, so the encoder can run once ahead of time:

```bash
uv run python -m kwm.data.cache --root data/pusht_noise --out data/cache/pusht_dinowm_196 --episodes 500
uv run python -m kwm.train data.use_cache=true model.load_encoder=false data.n_episodes=500
```

Each frame costs 150 KB at float16. The full dataset is 18,500 episodes of 100–300 frames, which comes to several hundred GB, and that is why DINO-WM encodes on the fly. A cache makes sense for subsets and for quick experiments. DINO-WM uses no image augmentation, so training from the cache gives exactly the same signal as training from video.

## The Push-T pipeline

| Piece | File | Ported from (dino_wm@0a9492f) |
| --- | --- | --- |
| Simulator: physics, rendering, success test | `kwm/envs/pusht.py` | `env/pusht/pusht_env.py`, `pusht_wrapper.py` |
| Batch of episodes for planning | `kwm/envs/base.py` | `env/venv.py` (run serially here) |
| Dataset: trajectories, normalization, 4-frame windows | `kwm/data/datasets.py` | `datasets/pusht_dset.py`, `traj_dset.py` |
| Token cache | `kwm/data/cache.py` | new |
| Train loop | `kwm/train.py` | `train.py` (optimizers and loss only) |
| Plan suite: goals, open-loop, MPC | `kwm/suites/plan.py`, `kwm/suites/common.py` | `plan.py`, `planning/evaluator.py`, `planning/mpc.py` |
| Viz suite: one goal as a video; the videos and images both suites write | `kwm/suites/viz.py` | new |
| Saved episodes: format, loading, replay | `kwm/suites/episodes.py` | new |
| Eval entry point and run folders | `kwm/eval.py`, `kwm/runs.py` | new |
| Finding models and suites by name | `kwm/registry.py` | new |

How each piece was checked:

- **Simulator.** I ran the original `PushTEnv` and the port side by side through 60 steps of pushing the T. States and rendered frames were identical. The port keeps DINO-WM's drawing and physics code unchanged and drops what Push-T never uses: other shapes, the coverage reward, keypoints and the display window.
- **Dataset.** `pusht_noise` arrives already split into `train/` and `val/`. DINO-WM's `split_ratio: 0.9` is never used by its Push-T loader. Actions are divided by 100 and then z-scored, and proprio is z-scored, exactly as in `pusht_dset.py`.
- **Goals.** The 50 goals are drawn with Python's `random` seeded with 99, in the same order as `plan.py`, so they should be the same goal set as in the paper. The CEM's own random draws cannot match DINO-WM's bit for bit, because torch's random stream depends on what else ran before, so expect a few goals to differ.
- **Executing plans.** Each execution replays every action so far from the episode's start state, as DINO-WM's evaluator does.
- **Not checked here.** The real data, the checkpoint and DINOv2, because the sandbox this was written in could not reach OSF or the DINOv2 weights host. The tests use a fake dataset rendered by the real simulator and a tiny stand-in for DINOv2.

## The released checkpoint

DINO-WM's Push-T checkpoint is on [OSF](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28), under `checkpoints`. It is not a state dict: `train.py:176–188` saves whole pickled modules (`predictor`, `action_encoder`, `proprio_encoder`, `decoder`, optimizers, `epoch`) whose classes live in DINO-WM's own `models` package. `load_released_checkpoint(model, path)` unpickles those classes as stand-ins, then copies their weights into our modules with strict loading. The port keeps DINO-WM's parameter names, so a strict load also checks that the architecture matches.

Unpickling runs arbitrary code, so only load checkpoint files from a source you trust.

DINOv2 is loaded from `torch.hub` (`facebookresearch/dinov2`, `dinov2_vits14`) on first use. Set `model.load_encoder=false` when only cached tokens are used.

## How the port was checked

- I built the original `VWorldModel` from the cloned repo at full Push-T size and saved a checkpoint the way `train.py` does. I then loaded it into `DinoWM` in a process without the original repo. `z_loss`, `z_visual_loss`, `z_proprio_loss` and a 5-step rollout all matched exactly.
- With the same seed, `plan_cem` returned exactly the same action means as the original `CEMPlanner`.
- `tests/test_dino_wm.py` covers the mask, causality, the parameter count, the token layout, the loss, rollout against the interface, the image pipeline, CEM, MPC, checkpoint loading and building from the configs.
- Not yet checked: the real OSF checkpoint and the DINOv2 weights, because the sandbox the port was written in could not reach those hosts. [Running it](#running-it), step 3, is that check: it should give about 0.86 open-loop and 0.90 MPC.

## Open questions

- Should K-WM's cache also use 196 patches, so both models see the same tokens, or keep 256 and give DINO-WM its own cache?
- Should the comparison turn on DINO-WM's simulator early stop to reproduce its published numbers, and then turn it off for the matched rows?
