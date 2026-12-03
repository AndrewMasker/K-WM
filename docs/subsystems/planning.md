# Planning

The planner searches over candidate action sequences by rolling **P** forward from the current belief `KWMBelief`, scoring final imagined states against a goal, executing the first action chunk of the best sequence, letting **C** correct with the observation that followed, and replanning (receding-horizon MPC). See [../method_overview.md](../method_overview.md#planning) and [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md).

## Per planning step

1. **Encode goal once.** Map the goal observation (image + optional goal proprio) into the model's cost space via `encode_goal(obs_g)`.
2. **CEM.** Sample candidate action sequences from a Gaussian, warm-started from the previous plan shifted by one chunk. Roll each candidate forward `horizon` steps with **P** (`open_loop_rollout`), starting from the current belief `KWMBelief.K` (expanded across candidates via `KWMBelief.expand_one`).
3. **Score.** Evaluate `goal_cost(final_belief, goal)` on each candidate's terminal imagined state.
4. **Refit** the Gaussian to the top elites; repeat for `opt_steps` iterations.
5. **Act.** Execute the first chunk of the best mean. **C** corrects **P**'s prediction for that chunk with the observation that followed.

## Cost per visual grounding variant

Having the planner call `encode_goal(obs)` and `goal_cost(belief, goal)` lets one shared belief-based CEM planner evaluate every K-WM variant without branching on `model.name`:

- **`kwm_patch`:** `encode_goal` encodes the goal frame with `DinoV2Encoder` + `visual_target` (plus normalized goal proprio when matching DINO-WM's α = 1 cost). `goal_cost` decodes the terminal belief with `D(K_final, patch_idx)` (all 196 patches for DINO-WM parity, or a fixed 1D `patch_idx` subset per planning step) + `ProprioReadout(K_final)` and computes MSE.
- **`kwm_lp` (planned):** `encode_goal` runs the stateless target encoder **E** once to produce `e_g = E(O_g)` (plus optional goal proprio). `goal_cost` scores `||H(K_final) - e_g||_2` (plus optional `ProprioReadout` MSE), with no patch decoder call inside CEM.

Known limits: a goal image also fixes the pusher's final position, and a terminal-only cost is myopic when Push-T requires going around the T first. Short horizons with replanning cover much of the second; a learned distance-to-goal head is the real fix.

## Defaults

CEM starting settings match DINO-WM's Push-T settings (`kwm/models/dino_wm/config.py`: 300 candidates, 30 elites, 30 iterations, horizon 5 model steps = 25 env steps, `var_scale = 1.0`), with 4 iterations kept as a fast-budget ablation (see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md)).

## Guarding against exploitation

- Keep candidate actions near the range covered in training and replan with short horizons.
- If plans look good imagined and fail when executed: add an ensemble of **P** with a disagreement penalty on the cost.

## Interface (planned belief planner integration)

```python
class BeliefModel(Protocol):
    def init_belief(self, obs, generator=None) -> KWMBelief: ...
    def predict(self, belief: KWMBelief, action: Tensor) -> KWMBelief: ...
    def correct(self, belief: KWMBelief, obs) -> KWMBelief: ...
    def encode_goal(self, obs) -> Any: ...
    def goal_cost(self, belief: KWMBelief, goal: Any) -> Tensor: ...   # (B,)
```

## Open questions

- Whether a learned distance-to-goal head is needed to get past local minima of feature distance.
- Whether intermediate imagined states should also be scored (running cost) before a goal head exists.
- Goal in **K**-space (running **C** on the goal frame and comparing **K** directly) vs. observation-target space (**D** / **E**).
