"""DINO-WM's paper-parity planner: CEM over action sequences inside receding-horizon MPC.

Ported from gaoyuezhou/dino_wm@0a9492f: planning/cem.py, planning/mpc.py and
planning/objectives.py (MIT licence, see LICENSE_DINO_WM). Settings are those
of conf/plan_pusht.yaml.

This entire module is DINO-WM paper parity, kept next to the model so the
baseline's published numbers can be reproduced directly. It drives
``model.encode_obs`` and ``model.rollout`` and restarts MPC from the single
latest observation on every replan; it does *not* use the step-by-step
``init_belief`` / ``predict`` / ``correct`` / ``decode`` belief-planning
adapter in model.py.

Added by this repo without changing DINO-WM's maths: ``_score_batched`` /
``batch_goals`` and ``rollout_batch_size`` (GPU batching with identical
per-goal RNG draws), the ``progress`` callback, recording ``plans`` for saved
episodes, and the ``PlanningEnv`` protocol.

Things worth knowing about DINO-WM's CEM
----------------------------------------
- It searches in *normalized* action space: mean 0, std ``var_scale = 1``,
  shape (horizon, frameskip * action_dim) = (5, 10). Nothing clamps the
  samples; the dataset normalization alone keeps them in a sensible range.
- Each iteration draws ``num_samples = 300`` sequences, forces the first one
  to be the current mean, scores all of them, and refits mean and std
  (unbiased ``torch.std``) to the best ``topk = 30``. There is no smoothing
  between iterations. 30 iterations (``opt_steps``).
- Each goal is optimized separately (a loop over the batch), with all 300
  candidates rolled out in parallel.
- The rollout starts from one frame: the current observation only.
- Early stop with the simulator. In DINO-WM, after every CEM iteration the
  evaluator executes the current mean in the *real* environment and stops
  optimizing once every episode succeeds (planning/cem.py:113-121). That uses
  ground truth during planning. It is exposed here as the optional
  ``early_stop`` callback and is off by default; turn it on only to
  reproduce DINO-WM's published numbers exactly.

The cost (objectives.py, ``mode: last``): MSE between the last imagined
frame's patch features and the goal frame's, averaged over all patches and
dims, plus ``alpha = 1`` times the MSE between the predicted and goal proprio
*embeddings* (10 dims, not raw proprio).

CEM in one picture
------------------
The cross-entropy method keeps a Gaussian over whole action sequences (one
mean and one std per (step, action dim), so 5 x 10 of each) and repeatedly
narrows it onto the sequences the model thinks work best::

    mu, sigma = warm start (or 0), var_scale
    repeat opt_steps (30) times:
        draw 300 sequences  a ~ N(mu, sigma^2)          (300, 5, 10)
        replace a[0] by mu                              so the mean itself is always tried
        cost[i] = objective_last(rollout(obs_0, a[i]), goal)
        elite = the 30 lowest-cost sequences
        mu, sigma = mean and std of elite               the Gaussian shrinks around good plans
    return mu                                           the plan

Cost of one plan on Push-T: 30 iterations x 300 candidates x 5 predictor
steps = 45,000 predictor steps per goal (docs/method_overview.md, "Starting
settings").
"""

from __future__ import annotations

from typing import Callable, Mapping, Protocol

import numpy as np
import torch

from .config import CEMConfig
from kwm.data.pusht import PUSHT_STATS

from .model import DinoWM


def objective_last(z_obs_pred: Mapping[str, torch.Tensor], z_obs_goal: Mapping[str, torch.Tensor], alpha: float = 1.0) -> torch.Tensor:
    """DINO-WM's ``objective_fn_last``: cost per candidate, shape (B,).

    z_obs_pred: {"visual": (B, T, P, 384), "proprio": (B, T, 10)} from a rollout.
    z_obs_goal: the same keys with T = 1, from ``model.encode_obs(goal_obs)``.

    cost = mean over (patches, dims) of (visual_pred - visual_goal)^2
         + alpha * mean over dims of (proprio_emb_pred - proprio_emb_goal)^2,
    using only the last imagined frame ("last" mode: where the plan ends up,
    not how it gets there).
    """
    def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Squared error between a (n, ...) and b (n, ...), averaged per row in float32: returns (n,)."""
        # Mean over every axis except the batch axis 0, so one number per candidate.
        return ((a.float() - b.float()) ** 2).mean(dim=tuple(range(1, a.dim())))

    # [:, -1:] keeps the time axis (size 1) so it lines up with the goal's T = 1.
    loss_visual = mse(z_obs_pred["visual"][:, -1:], z_obs_goal["visual"])
    # (B,): proprio-embedding error at the end of the plan
    loss_proprio = mse(z_obs_pred["proprio"][:, -1:], z_obs_goal["proprio"])
    return loss_visual + alpha * loss_proprio


def _repeat(obs: Mapping[str, torch.Tensor], i: int, n: int) -> dict[str, torch.Tensor]:
    """Take batch element i of every tensor and repeat it n times."""
    # v[i : i + 1] keeps the batch axis (size 1); expand makes it size n
    # without copying, so all n candidates start from the same observation.
    return {k: v[i : i + 1].expand(n, *v.shape[1:]) for k, v in obs.items()}


def _score(model: DinoWM, obs_0, z_goal, i: int, action: torch.Tensor, alpha: float,
           rollout_batch_size: int | None) -> torch.Tensor:
    """Cost of each candidate in ``action`` (N, horizon, A) for start/goal pair i, in chunks.

    Returns (N,) costs. Splitting into chunks changes nothing but peak memory:
    each candidate's rollout is independent of the others.
    """
    costs = []                                               # one (chunk,) tensor of costs per chunk
    for a in action.split(rollout_batch_size or len(action)):  # chunks of (<= rollout_batch_size, horizon, A)
        # imagine every candidate in the chunk from goal i's start frame
        z_obs, _ = model.rollout(_repeat(obs_0, i, len(a)), a)
        # compare each final frame with goal i
        costs.append(objective_last(z_obs, _repeat(z_goal, i, len(a)), alpha))
    return torch.cat(costs)


def _score_batched(
    model: DinoWM,
    obs_0: Mapping[str, torch.Tensor],
    z_goal: Mapping[str, torch.Tensor],
    actions: torch.Tensor,
    alpha: float,
    rollout_batch_size: int | None,
    on_goals_done: Callable[[int, list[float]], None] | None = None,
) -> torch.Tensor:
    """Score (B, N, horizon, A) candidates across all B goals in chunks of ``rollout_batch_size``.

    Returns (B, N) costs. Packing multiple goals into one rollout batch better
    utilizes the GPU when B > 1 and ``rollout_batch_size`` exceeds N (or does
    not divide N), while keeping zero-copy views whenever a chunk belongs to a
    single goal. Calls ``on_goals_done(first_goal, best_costs)`` whenever one
    or more goals finish all N candidates.
    """
    b, n, h, a_dim = actions.shape
    total = b * n                                            # total candidate rollouts this iteration
    step = rollout_batch_size or total                       # None = all B * N candidates in one batch
    flat_act = actions.reshape(total, h, a_dim)              # (B * N, horizon, A)
    costs: torch.Tensor | None = None                        # allocated on chunk 0 to match objective_last's dtype
    done_goals = 0                                           # how many goals have all N candidates scored
    for start in range(0, total, step):
        end = min(start + step, total)
        act_chunk = flat_act[start:end]                      # (chunk, horizon, A)
        g0, g1 = start // n, (end - 1) // n                  # pure Python ints: zero GPU syncs
        if g0 == g1:                                         # whole chunk is one goal -> zero-copy expand view
            obs_chunk = _repeat(obs_0, g0, end - start)
            goal_chunk = _repeat(z_goal, g0, end - start)
        else:                                                # chunk spans multiple goals -> gather by goal index
            gid = torch.arange(start, end, device=actions.device) // n
            obs_chunk = {k: v[gid] for k, v in obs_0.items()}
            goal_chunk = {k: v[gid] for k, v in z_goal.items()}
        z_obs, _ = model.rollout(obs_chunk, act_chunk)
        chunk_costs = objective_last(z_obs, goal_chunk, alpha)
        if costs is None:
            costs = torch.empty(total, device=actions.device, dtype=chunk_costs.dtype)
        costs[start:end] = chunk_costs
        new_done = end // n
        if on_goals_done is not None and new_done > done_goals:
            # One small transfer for the goal(s) that just finished in this chunk.
            finished = costs[done_goals * n : new_done * n].reshape(new_done - done_goals, n)
            on_goals_done(done_goals, finished.min(dim=1).values.tolist())
            done_goals = new_done
    assert costs is not None
    return costs.reshape(b, n)


def plan_cem(
    model: DinoWM,
    obs_0: Mapping[str, torch.Tensor],
    obs_goal: Mapping[str, torch.Tensor],
    cfg: CEMConfig | None = None,
    init_actions: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    early_stop: Callable[[torch.Tensor], bool] | None = None,
    progress: Callable[[dict], None] | None = None,
    rollout_batch_size: int | None = None,
    batch_goals: bool = True,
) -> tuple[torch.Tensor, list[float]]:
    """Plan one action sequence per start/goal pair (planning/cem.py:65-123).

    obs_0, obs_goal: observation dicts with one frame each, batch B.
    init_actions: (B, t, A) with t <= horizon to warm-start the mean (MPC
        passes the unexecuted remainder of the previous plan).
    early_stop: called with the current means (B, horizon, A) after every
        iteration; returning True ends the search (DINO-WM's simulator check).
    generator: optional torch.Generator, so a test can make the noise repeatable.
    progress: optional callback, not in DINO-WM. Called once before the first
        iteration with {"start": True, "iters", "goals"} to start the timer,
        then after each goal of each iteration with {"iter", "iters", "goal",
        "goals", "best", "prev_cost"}: 1-based counters, that goal's best cost
        this iteration and the previous iteration's mean best cost (None in
        the first). Then once more with {"early_stop": iter} if the simulator
        check ends the search. Only plain Python numbers already computed are
        passed, so it adds no GPU syncs.
    rollout_batch_size: max candidates per ``model.rollout`` call (None = all
        at once). Bounds peak GPU memory without changing the math.
    batch_goals: if True, pack candidates across all B goals into shared
        rollout chunks and refit all B Gaussians in one vectorized step. Uses
        the same per-goal RNG draw order as ``batch_goals=False``.

    Returns the means (B, horizon, A), normalized actions, and the best cost
    found at each iteration, averaged over the batch.
    """
    cfg = cfg or CEMConfig()                   # DINO-WM's Push-T settings unless the caller passes others
    if rollout_batch_size is not None and rollout_batch_size < 1:
        raise ValueError(f"rollout_batch_size must be >= 1 or None, got {rollout_batch_size}")
    with torch.inference_mode():               # skips both autograd and version/view tracking during search
        model.eval()                           # dropout off, so rollouts are deterministic
        device = next(model.parameters()).device  # run the search wherever the model lives (CPU or GPU)
        a_dim = model.cfg.model_action_dim     # 10
        n_evals = obs_0["proprio"].shape[0]    # B, the number of start/goal pairs

        # init_mu_sigma: mean is the warm start padded with zeros, std var_scale.
        # mu, sigma: (B, horizon, A). Zero is the dataset's average action, since actions are z-scored.
        if init_actions is None:
            mu = torch.zeros(n_evals, 0, a_dim, device=device)
        else:
            if init_actions.shape[1] > cfg.horizon:
                raise ValueError(f"init_actions has {init_actions.shape[1]} steps, more than horizon={cfg.horizon}")
            mu = init_actions.to(device).clone()  # never mutate the caller's warm-start tensor in place
        # a warm start is shorter than the horizon (MPC executed part of the old plan)
        if mu.shape[1] < cfg.horizon:
            # pad the missing steps with the average action, 0
            mu = torch.cat([mu, torch.zeros(n_evals, cfg.horizon - mu.shape[1], a_dim, device=device)], dim=1)
        # the std is always reset to var_scale, even with a warm start
        sigma = cfg.var_scale * torch.ones(n_evals, cfg.horizon, a_dim, device=device)

        # Encode obs_0's images and obs_goal once up front. Without pre-encoding obs_0,
        # rollout() would re-run the frozen DINOv2 encoder on every chunk of every CEM
        # iteration (hundreds of thousands of identical encodes per eval). Proprio stays
        # raw so rollout()'s encode_obs() skips DINOv2 on 4-D tokens and runs proprio_encoder.
        if obs_0["visual"].dim() == 5:
            obs_0 = {"visual": model.encode_obs(obs_0)["visual"], "proprio": obs_0["proprio"]}
        # Encode the goal once: {"visual": (B, 1, P, 384), "proprio": (B, 1, 10)}.
        z_goal = model.encode_obs(obs_goal)
        if progress is not None:               # start the progress clock before Goal 1 runs
            progress({"start": True, "iters": cfg.opt_steps, "goals": n_evals})
        history: list[float] = []              # best cost per iteration, for logging and tests
        for it in range(cfg.opt_steps):        # CEM iterations (30)
            if batch_goals:
                # Draw per-goal noise in the exact same order as DINO-WM's per-goal loop so
                # batch_goals=True and batch_goals=False evaluate identical candidates.
                noise = torch.stack([
                    torch.randn(cfg.num_samples, cfg.horizon, a_dim, device=device, generator=generator)
                    for _ in range(n_evals)
                ])                             # (B, N, horizon, A)
                actions = noise * sigma[:, None] + mu[:, None]  # (B, N, horizon, A)
                actions[:, 0] = mu             # candidate 0 of every goal is its current mean

                prev_cost = history[-1] if history else None

                def _report_done(first_goal: int, mins: list[float], _it: int = it, _prev: float | None = prev_cost) -> None:
                    for offset, best_val in enumerate(mins):
                        progress({"iter": _it + 1, "iters": cfg.opt_steps, "goal": first_goal + offset + 1,
                                  "goals": n_evals, "best": best_val, "prev_cost": _prev})

                costs = _score_batched(model, obs_0, z_goal, actions, cfg.alpha, rollout_batch_size,
                                       on_goals_done=_report_done if progress is not None else None)
                top = torch.argsort(costs, dim=1)[:, : cfg.topk]  # (B, topk) elite indices per goal
                elites = actions.gather(1, top[:, :, None, None].expand(-1, -1, cfg.horizon, a_dim))
                mu = elites.mean(dim=1)        # (B, horizon, A)
                sigma = elites.std(dim=1)      # (B, horizon, A), unbiased (n - 1) std matching DINO-WM
                best = costs.gather(1, top[:, :1]).squeeze(1).tolist()  # one small transfer for all B goals
            else:
                best = []                      # best cost of each goal in this iteration
                for i in range(n_evals):       # each goal is planned on its own, as in DINO-WM
                    # 1. Sample candidates around the current Gaussian: (N, horizon, A).
                    noise = torch.randn(cfg.num_samples, cfg.horizon, a_dim, device=device, generator=generator)
                    action = noise * sigma[i] + mu[i]  # reparameterize: N(0, 1) -> N(mu, sigma^2); (N, horizon, A)
                    action[0] = mu[i]          # keep the current mean among the candidates
                    # 2. Score every candidate by imagining it with the world model.
                    cost = _score(model, obs_0, z_goal, i, action, cfg.alpha, rollout_batch_size)
                    # 3. Keep the topk cheapest (the "elites").
                    top = torch.argsort(cost)[: cfg.topk]
                    best.append(cost[top[0]].item())  # top[0] is the single cheapest candidate
                    if progress is not None:   # the suites' status line (kwm/progress.py)
                        progress({"iter": it + 1, "iters": cfg.opt_steps, "goal": i + 1, "goals": n_evals,
                                  "best": best[-1], "prev_cost": history[-1] if history else None})
                    # 4. Refit the Gaussian to the elites. torch.std is the unbiased
                    #    (n - 1) estimate, matching DINO-WM.
                    mu[i] = action[top].mean(dim=0)
                    # (horizon, A): the spread of the elites, so the search narrows as they agree
                    sigma[i] = action[top].std(dim=0)
            history.append(float(np.mean(best)))  # average over goals
            # optional: ask the real simulator whether the current means already succeed
            if early_stop is not None and early_stop(mu):
                if progress is not None:
                    progress({"early_stop": it + 1})
                break                          # stop optimizing; mu is the plan
    # Clone the small (B, horizon, A) plan outside inference_mode so callers running with
    # autograd enabled (e.g. notebooks or tests) can pass mu straight into model.rollout().
    return mu.clone(), history


class PlanningEnv(Protocol):
    """What ``plan_mpc`` needs from an environment (a batch of B episodes).

    Push-T itself is not in this package: DINO-WM's env/pusht needs pymunk
    and its own wrapper, and kwm/envs/ is where an env belongs.

    The plan suite's ``ReplayFromStart`` (kwm/suites/common.py) is the
    implementation used for Push-T. A ``Protocol`` is structural typing: any
    class with these two methods counts, no inheritance needed.
    """

    def execute(self, actions: torch.Tensor) -> Mapping[str, torch.Tensor]:
        """Run (B, t, frameskip * action_dim) normalized actions from the current
        states and return the final observation dict (one frame, model inputs)."""
        ...

    def success(self) -> np.ndarray:
        """(B,) bool: has each episode met the success test in its current state."""
        ...


@torch.inference_mode()
def plan_mpc(
    model: DinoWM,
    env: PlanningEnv,
    obs_0: Mapping[str, torch.Tensor],
    obs_goal: Mapping[str, torch.Tensor],
    cfg: CEMConfig | None = None,
    n_taken_actions: int = 5,
    max_replans: int | None = None,
    generator: torch.Generator | None = None,
    early_stop: Callable[[torch.Tensor], bool] | None = None,
    progress: Callable[[dict], None] | None = None,
    rollout_batch_size: int | None = None,
    batch_goals: bool = True,
) -> dict[str, np.ndarray]:
    """Receding-horizon MPC around ``plan_cem`` (planning/mpc.py:73-140).

    Each replan: CEM from the latest observation, execute the first
    ``n_taken_actions`` steps (5, the whole plan, on Push-T), warm-start the
    next CEM with the rest. Success is sticky: an episode counts as solved if
    it met the test after *any* replan, and from then on gets zero actions
    (DINO-WM writes the normalized value of a zero env action).

    ``max_replans = None`` is DINO-WM's setting (no cap: replan until all
    succeed). The comparison doc proposes a cap of 4; pass it explicitly.

    ``early_stop`` is passed to every ``plan_cem`` call (DINO-WM's simulator
    check; off by default).

    ``progress`` (not in DINO-WM) receives ``plan_cem``'s updates with a
    "replan" key added, and after each replan {"replan_done", "solved",
    "newly", "goals"}: counts of episodes solved so far and just now.

    Returns {"success": (B,) bool, "replans_to_success": (B,) float, inf if
    never, "replans": number of replans run, "plans": (replans, B, horizon, A)
    each replan's full CEM mean in normalized units, of which the first
    ``n_taken_actions`` steps were executed}. "plans" is not in DINO-WM; the
    plan suite saves it so a figure can show what was intended.
    """
    cfg = cfg or CEMConfig()                          # same defaults as plan_cem
    if not 1 <= n_taken_actions <= cfg.horizon:       # must execute at least one chunk and at most the full plan
        raise ValueError(f"n_taken_actions ({n_taken_actions}) must be in [1, {cfg.horizon}]")
    if max_replans is not None and max_replans < 1:   # 0 replans would execute nothing
        raise ValueError(f"max_replans must be >= 1 or None, got {max_replans}")
    n_evals = obs_0["proprio"].shape[0]               # B, the number of episodes
    is_success = np.zeros(n_evals, dtype=bool)        # nobody has succeeded yet
    # inf = "has not succeeded"; replaced by the replan count when it does
    replans_to_success = np.full(n_evals, np.inf)
    # memo: the part of the last plan that was not executed, used as the next warm start.
    cur_obs, memo = obs_0, None
    zero_action = _normalized_zero_action(model)      # (10,)
    plans = []                                        # each replan's CEM mean, (B, horizon, A)

    it = 0                                            # replans run so far
    # stop when all succeed or the cap is reached
    while not is_success.all() and (max_replans is None or it < max_replans):
        # DINO-WM restarts from the latest single observation every time (no belief carried over).
        # Tag the planner's updates with this replan's number (it is bound now, via the default argument).
        cem_progress = None if progress is None else (lambda d, r=it + 1: progress({**d, "replan": r}))
        actions, _ = plan_cem(model, cur_obs, obs_goal, cfg, init_actions=memo, generator=generator,
                              early_stop=early_stop, progress=cem_progress,
                              rollout_batch_size=rollout_batch_size, batch_goals=batch_goals)
        plans.append(actions.detach().float().cpu().numpy())  # kept for the saved episodes, not used here
        taken = actions[:, :n_taken_actions].clone()  # (B, n_taken, 10)
        # Episodes that already succeeded stand still (boolean-mask indexing over the batch).
        taken[torch.as_tensor(is_success, device=taken.device)] = zero_action.to(taken.device)
        memo = actions[:, n_taken_actions:]           # empty when the whole plan is executed (Push-T)
        cur_obs = env.execute(taken)                  # act in the real simulator; get the new one-frame observation
        newly = env.success() & ~is_success           # episodes that pass the test now and had not before
        replans_to_success[newly] = it + 1            # record when they first succeeded (1-based)
        is_success |= newly                           # sticky: once solved, always solved
        if progress is not None:
            progress({"replan_done": it + 1, "solved": int(is_success.sum()), "newly": int(newly.sum()),
                      "goals": n_evals})
        it += 1                                       # one more replan done
    plans = np.stack(plans) if plans else np.zeros((0, n_evals, cfg.horizon, model.cfg.model_action_dim), np.float32)
    return {"success": is_success, "replans_to_success": replans_to_success, "replans": it, "plans": plans}


def _normalized_zero_action(model: DinoWM) -> torch.Tensor:
    """A zero env action in model units: (0 - mean) / std, repeated frameskip times."""
    # Because actions are z-scored, "don't move" is not 0 in model units.
    per_step = (0.0 - PUSHT_STATS["action_mean"]) / PUSHT_STATS["action_std"]
    if per_step.numel() != model.cfg.action_dim:  # the Push-T statistics are for 2-D actions only
        # Not Push-T sized (e.g. a tiny test model): fall back to zeros.
        per_step = torch.zeros(model.cfg.action_dim)
    return per_step.repeat(model.cfg.frameskip)   # (2,) -> (10,): the same zero action for each of the 5 env steps
