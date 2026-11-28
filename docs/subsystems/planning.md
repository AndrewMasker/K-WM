# Planning

The planner searches over action sequences by rolling P forward from the current belief, scores imagined states against a goal, executes the first action chunk of the best sequence, lets C correct with the next observation, and searches again (receding-horizon MPC).

## Per planning step

1. **Draw the worlds.** From C's latest π, sample N starting K_s. For each world and each imagined step, draw the random numbers P will use to sample K_s from π̂. These are shared by every candidate (common random numbers).
2. **CEM.** Sample candidate action sequences from a Gaussian, warm-started from the previous plan shifted by one chunk. For each candidate and each world, roll P over the horizon.
3. **Score.** Decode the final imagined state with D at the fixed patch subset and compare against the goal tokens. Combine a candidate's N costs as mean + β · std.
4. **Refit** the Gaussian to the elites; repeat for the set number of iterations.
5. **Act.** Execute the first chunk of the best mean. C corrects P's prediction for that chunk with the observation that follows.

## Cost

The goal frame is encoded by the frozen encoder, then LayerNorm'd and PCA-reduced like the training target. The cost is MSE between D(final imagined state) and those goal tokens over a fixed subset of patches, 64 by default, fixed for the whole planning step so every candidate is scored on the same patches.

Known limits: a goal image also fixes the pusher's final position, and a terminal-only cost is myopic. Short horizons and replanning cover much of the second; a learned distance-to-goal head is the real fix.

## Defaults

| Setting | Start at |
| --- | --- |
| Candidates per iteration | 300 |
| Elites | 30 |
| CEM iterations | 4 |
| Worlds per candidate (N) | 4 |
| Horizon | 5 action chunks |
| Patches in the cost | 64 |
| β | 0, then a small positive value |

**Compute per planning step** is candidates × worlds × iterations × horizon P steps plus candidates × worlds × iterations D calls. At the defaults that is 300 × 4 × 4 × 5 = 24,000 P steps. DINO-WM's Push-T config uses 300 candidates, 30 elites, 30 iterations and horizon 5 (45,000 model steps per plan), and its cost adds a proprio term to the patch MSE. The DINO-WM comparison runs both models at 30 and at 4 iterations (see [../experiments/dino_wm_comparison.md](../experiments/dino_wm_comparison.md)).

## Guarding against exploitation

- Clamp actions to the range seen in training and smooth them across chunks.
- Replan every chunk.
- If plans look good imagined and fail executed: an ensemble of P with a disagreement penalty added to the cost.

## Interface

```python
class Planner:
    def plan(self, belief: KState, goal_tokens, prev_plan=None) -> Tensor:
        """Returns the action sequence (horizon × chunk × d_a); the caller executes the first chunk."""
```

## Open questions

- How to train a distance-to-goal head that sees past local minima of the feature distance.
- Whether intermediate imagined states should also be scored (a running cost) before a goal head exists.
