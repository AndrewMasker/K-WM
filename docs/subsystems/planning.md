# Planning

The shared belief planner lives in [`kwm/planning/belief_cem.py`](../../kwm/planning/belief_cem.py) (`planner=belief_cem`, [`configs/planner/belief_cem.yaml`](../../configs/planner/belief_cem.yaml)) and plugs into both `suite=plan` and `suite=viz`. It searches over candidate action sequences by rolling **P** forward from the current belief (`KWMBelief` or `DinoWMBelief`), scoring terminal imagined states against a goal, executing the first `chunks_per_replan` action chunks, letting **P** + **C** filter every executed chunk and its resulting observation, and replanning (receding-horizon MPC). See [../method_overview.md](../method_overview.md#planning) and [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

## Per planning step

1. **Encode goal once.** Map the goal observation (image + proprio) into the model's cost space via `encode_goal(obs_g)`.
2. **CEM (`plan_belief_cem`).** Sample candidate action sequences from a Gaussian, warm-started from the unexecuted tail of the previous plan. Roll each candidate forward `horizon` steps with `model.predict`, starting from the current belief (expanded across candidates via `expand_one` / `select` for batched rollouts).
3. **Score.** Evaluate `goal_cost(final_belief, goal, alpha=cfg.alpha)` on each candidate's terminal imagined state.
4. **Refit** the Gaussian to the top elites (`topk`, unbiased `torch.std`); repeat for `opt_steps` iterations.
5. **Act and filter (`plan_belief_mpc`).** Execute the first `n_taken_actions` chunks via `env.execute_steps(taken)` and step `predict` then `correct` across every executed chunk and its resulting observation before the next replan.

## Cost per grounding variant

Having the planner call `encode_goal(obs)` and `goal_cost(belief, goal, alpha)` lets one shared belief-based CEM planner evaluate every K-WM variant (and `DinoWM`) without branching on `model.name`:

- **`kwm_patch`:** `encode_goal` encodes the goal observation (visual frame via `DinoV2Encoder` + `visual_target`, plus normalized goal proprio) into `PatchGoal`. When `decoder.n_plan_patches` is `None` (default), all `n_patches` are kept for DINO-WM parity; setting `decoder.n_plan_patches` samples one shared 1D `patch_idx` subset. `goal_cost` decodes the terminal belief with the multimodal decoder **D**—visual MSE via **D**\_vis(`K_final`, `goal.patch_idx`) + `alpha` × proprio MSE via **D**\_prop(`K_final`) (skipping **D**\_prop when `alpha == 0`).
- **`dino_wm`:** `encode_goal` returns `DinoWMGoal` (visual tokens + proprio embedding) and `goal_cost` computes the same terminal MSE as `objective_last`.
- **`kwm_lp`:** `encode_goal` runs the stateless multimodal target encoder **E** once over all modalities of the goal observation (image + proprio) to produce `LpGoal(target=E(O_g))`. `goal_cost` scores elementwise MSE `KWMLp.target_dist(H(K_final), goal.target)` with no decoder **D** inside CEM, and raises `ValueError` if `alpha != 1.0` (since there is no separate proprio head).

Known limits: a goal image also fixes the pusher's final position, and a terminal-only cost is myopic when Push-T requires going around the T first. Short horizons with replanning cover much of the second; a learned distance-to-goal head is the real fix.

## Settings

All CEM settings and defaults live once in `BeliefCEMConfig` ([`kwm/planning/config.py`](../../kwm/planning/config.py)), matching DINO-WM's Push-T search budget (`CEMConfig` in `kwm/models/dino_wm/config.py`). See [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md) for the 30-iteration main budget and 4-iteration ablation (`planner.opt_steps=4`), vision-only ablation (`planner.alpha=0.0`), and patch-subset ablation (`model.decoder.n_plan_patches=64`).

## Guarding against exploitation

- Keep candidate actions near the range covered in training and replan with short horizons.
- If plans look good imagined and fail when executed: add an ensemble of **P** with a disagreement penalty on the cost.

## Interface (`kwm/planning/belief_cem.py`)

```python
class BeliefModel(Protocol):
    def init_belief(self, obs, generator=None) -> Belief: ...
    def predict(self, belief: Belief, action: Tensor) -> Belief: ...
    def correct(self, belief: Belief, obs) -> Belief: ...
    def encode_goal(self, obs, generator=None) -> Goal: ...
    def goal_cost(self, belief: Belief, goal: Goal, alpha: float = 1.0) -> Tensor: ...  # (B,)
```

`Belief` and `Goal` each implement `expand_one(index, n)` and `select(indices)` so `_score` and `_score_batched` batch candidates across goals without knowing each model's internal representation. Models may also define an optional `rollout_belief(belief, actions) -> Belief` fast path (used by `DinoWM` to share its prefix KV cache and last-layer query trim with `planner=dino_wm_cem`).

## Open questions

- Whether a learned distance-to-goal head is needed to get past local minima of feature distance.
- Whether intermediate imagined states should also be scored (running cost) before a goal head exists.
- Goal in **K**-space (running **C** on the goal frame and comparing **K** directly) vs. observation-target space (**D** / **E**).
