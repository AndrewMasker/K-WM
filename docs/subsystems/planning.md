# Planning

The planner searches over action sequences by rolling P and F forward from the current belief (K̂, Q, π), scores imagined states against a goal, executes the first action chunk of the best sequence, lets C correct with the next observation, and searches again (receding-horizon MPC).

## Per planning step

1. **Draw the worlds.** For each of N worlds, sample from C's latest π and fold it into the current K̂ with F, giving N starting states. For each world and each imagined step, also draw the slot noise ε and the random numbers used to sample from π̂. All of these are shared by every candidate (common random numbers).
2. **CEM.** Sample candidate action sequences from a Gaussian, warm-started from the previous plan shifted by one chunk. For each candidate and each world, roll over the horizon: P gives K̂, Q and π̂, a sample is drawn from π̂ with that world's random numbers, and F folds it.
3. **Score.** Decode the final imagined state with D at the fixed patch subset and compare against the goal tokens. Combine a candidate's N costs as mean + β · std.
4. **Refit** the Gaussian to the elites; repeat for the set number of iterations.
5. **Act.** Execute the first chunk of the best mean. C corrects P's prediction for that chunk with the observation that follows.

## Shared random numbers

Every candidate is scored against the same N worlds, so differences in score come from the actions alone.

| Sampled | From | Random numbers |
| --- | --- | --- |
| Starting world | A sample from C's latest π, folded into the current K̂ | One set per world, shared by all candidates |
| Slot noise at each imagined step | The learned slot Gaussian | One set per world and step, shared by all candidates |
| Sample at each imagined step | P's π̂ | One set per world and step, shared by all candidates |

## Cost

The goal frame is encoded by the frozen encoder, then LayerNorm'd and PCA-reduced like the training target. The cost is MSE between D(final imagined state) and those goal tokens over a fixed subset of patches, 64 by default, fixed for the whole planning step so every candidate is scored on the same patches.

Known limits: a goal image also fixes the pusher's final position, and a terminal-only cost is myopic. Short horizons and replanning cover much of the second; a learned distance-to-goal head is the real fix.

## Defaults

| Setting | Start at |
| --- | --- |
| Candidates per iteration | 300 |
| Elites | 30 |
| CEM iterations | 30, matching DINO-WM's Push-T planner; 4 is kept as an ablation |
| Worlds per candidate (N) | 4 |
| Horizon | 5 action chunks |
| Patches in the cost | 64 |
| β | 0, then a small positive value |

**Compute per planning step** is candidates × worlds × iterations × horizon P and F steps plus candidates × worlds × iterations D calls. At the defaults that is 300 × 4 × 30 × 5 = 180,000 P and F steps over N_k = 16 tokens, plus 300 × 4 × 30 = 36,000 D calls. DINO-WM's Push-T config uses 300 candidates, 30 elites, 30 iterations and horizon 5 (45,000 model steps per plan), and its cost adds a proprio term to the patch MSE. The DINO-WM comparison runs both models at 30 iterations and, as an ablation, at 4 (see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md)).

## Guarding against exploitation

- Clamp actions to the range seen in training and smooth them across chunks.
- Replan every chunk.
- If plans look good imagined and fail executed: an ensemble of P with a disagreement penalty added to the cost.

## Interface

```python
class Planner:
    def plan(self, belief: Belief, goal_tokens, prev_plan=None) -> Tensor:
        """Returns the action sequence (horizon × chunk × d_a); the caller executes the first chunk."""
```

## Open questions

- How to train a distance-to-goal head that sees past local minima of the feature distance.
- Goal in K-space: run C and F on the goal frame from the learned start and compare K directly. Tokens may bind to objects differently, and different sampled worlds blur a raw distance.
- Whether intermediate imagined states should also be scored (a running cost) before a goal head exists.
