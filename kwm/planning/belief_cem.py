"""Model-agnostic belief-based CEM planner and receding-horizon MPC (see docs/subsystems/planning.md).

Unlike DINO-WM's paper-parity planner in kwm/models/dino_wm/planning.py (which
drives ``model.rollout`` and restarts MPC from a single fresh frame each
replan), this module plans purely through the predict/correct belief interface
so any world model implementing ``BeliefModel`` (``KWMPatch``, ``DinoWM``, and
future ``KWMLp``) runs under the exact same search without branching on
``model.name``:

1. **Encode goal once** via ``model.encode_goal(obs_goal)``.
2. **CEM (``plan_belief_cem``):** sample candidate action sequences in
   normalized action space around a Gaussian ``(mu, sigma)`` (keeping candidate
   0 equal to ``mu``), roll the current belief forward ``horizon`` steps with
   ``model.predict``, score each terminal belief with
   ``model.goal_cost(final_belief, goal, alpha=cfg.alpha)``, and refit
   ``(mu, sigma)`` to the best ``topk`` elites using unbiased ``torch.std``.
3. **Receding-horizon MPC (``plan_belief_mpc``):** initialize ``belief`` from
   ``obs_0`` via ``model.init_belief``, plan with ``plan_belief_cem``, execute
   the first ``n_taken_actions`` chunks in the environment via
   ``env.execute_steps``, and step the predict/correct filter
   (``model.predict`` then ``model.correct``) across every executed chunk and
   its resulting observation before the next replan.

GPU batching (``batch_goals`` and ``rollout_batch_size``), progress reporting
(``PlanReporter`` in kwm/suites/common.py), optional simulator ``early_stop``,
sticky MPC success, and saved ``plans`` match kwm/models/dino_wm/planning.py so
DINO-WM and K-WM evaluations share the exact same suites and protocols.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import torch

from kwm.data.pusht import PUSHT_STATS

from .config import BeliefCEMConfig


class Belief(Protocol):
    """Any world-model belief state (e.g. ``KWMBelief``, ``DinoWMBelief``) carrying a batch of B states."""

    def __len__(self) -> int:
        """Batch size B of this belief."""
        ...

    def expand_one(self, index: int, n: int) -> Belief:
        """Repeat batch element ``index`` ``n`` times as a zero-copy view (for scoring N candidates)."""
        ...

    def select(self, indices: torch.Tensor) -> Belief:
        """Gather batch elements by 1D integer tensor ``indices`` (for multi-goal rollout batching)."""
        ...


class Goal(Protocol):
    """Any encoded planning goal (e.g. ``PatchGoal``, ``DinoWMGoal``) carrying a batch of B goals."""

    def expand_one(self, index: int, n: int) -> Goal:
        """Repeat goal ``index`` ``n`` times as a zero-copy view (for scoring N candidates)."""
        ...

    def select(self, indices: torch.Tensor) -> Goal:
        """Gather goals by 1D integer tensor ``indices`` (for multi-goal rollout batching)."""
        ...


class BeliefModel(Protocol):
    """What the belief planner needs from a world model (``KWMPatch``, ``DinoWM``, future ``KWMLp``)."""

    cfg: Any

    def eval(self) -> Any:
        """Switch the model to evaluation mode (deterministic predict/correct, no dropout)."""
        ...

    def parameters(self) -> Any:
        """Model parameters (used to locate the device)."""
        ...

    def init_belief(self, obs: Mapping[str, torch.Tensor],
                    generator: torch.Generator | Sequence[torch.Generator] | None = None) -> Belief:
        """First frame (B, 1, ...) -> initial belief for B episodes."""
        ...

    def predict(self, belief: Belief, action: torch.Tensor) -> Belief:
        """P: current belief and one action chunk (B, model_action_dim) -> next predicted belief."""
        ...

    def correct(self, belief: Belief, obs: Mapping[str, torch.Tensor]) -> Belief:
        """C: predicted belief and the single observation frame (B, 1, ...) that followed -> corrected belief."""
        ...

    def encode_goal(self, obs: Mapping[str, torch.Tensor], generator: torch.Generator | None = None) -> Goal:
        """Goal frame (B, 1, ...) -> encoded goal target in the model's cost space."""
        ...

    def goal_cost(self, belief: Belief, goal: Goal, alpha: float = 1.0) -> torch.Tensor:
        """Score terminal belief against encoded goal -> (B,) per-candidate cost."""
        ...


class BeliefPlanningEnv(Protocol):
    """What ``plan_belief_mpc`` needs from an environment (a batch of B episodes).

    ``ReplayFromStart`` (kwm/suites/common.py) implements this alongside
    DINO-WM's ``PlanningEnv``. Unlike ``execute`` (which returns only the last
    frame), ``execute_steps`` returns every model-step observation produced by
    the executed action chunks so the predict/correct filter updates at every
    chunk boundary.
    """

    def execute_steps(self, actions: torch.Tensor) -> Mapping[str, torch.Tensor]:
        """Run (B, n_taken, frameskip * action_dim) normalized actions and return the
        ``n_taken`` resulting model-step observations (B, n_taken, ...)."""
        ...

    def success(self) -> np.ndarray:
        """(B,) bool: has each episode met the success test in its current state."""
        ...


# --------------------------------------------------------------- rollout & scoring


def _rollout_belief(model: BeliefModel, belief: Belief, actions: torch.Tensor) -> Belief:
    """Roll ``belief`` open-loop along ``actions`` (N, horizon, A) -> terminal belief.

    Uses the model's optional ``rollout_belief(belief, actions)`` fast path when
    present (e.g. ``DinoWM``'s prefix KV cache and last-layer query trim), and
    otherwise steps ``model.predict`` one chunk at a time.
    """
    rollout_fn = getattr(model, "rollout_belief", None)
    if rollout_fn is not None:                               # optional fast path (same math as looping predict)
        return rollout_fn(belief, actions)
    for j in range(actions.shape[1]):                        # step P once per horizon chunk; keep only the latest belief
        belief = model.predict(belief, actions[:, j])
    return belief


def _resolve_generators(
    generator: torch.Generator | Sequence[torch.Generator] | None,
    n_evals: int,
) -> list[torch.Generator | None]:
    """Turn a single generator, a per-goal sequence, or None into a length-``n_evals`` list."""
    if generator is None or isinstance(generator, torch.Generator):
        return [generator] * n_evals                         # shared RNG stream across goals in order 0..B-1
    gens = list(generator)
    if len(gens) != n_evals:                                 # fail loudly on mismatched per-goal count
        raise ValueError(f"expected {n_evals} generators for {n_evals} goals, got {len(gens)}")
    return gens


def _score(
    model: BeliefModel,
    belief: Belief,
    goal: Goal,
    i: int,
    action: torch.Tensor,
    alpha: float,
    rollout_batch_size: int | None,
) -> torch.Tensor:
    """Cost of each candidate in ``action`` (N, horizon, A) for start/goal pair i, in chunks.

    Returns (N,) costs. Splitting into chunks bounds peak memory without
    changing the math, since candidate rollouts are independent.
    """
    costs = []                                               # one (chunk,) tensor of costs per chunk
    for a in action.split(rollout_batch_size or len(action)):  # chunks of (<= rollout_batch_size, horizon, A)
        final = _rollout_belief(model, belief.expand_one(i, len(a)), a)
        costs.append(model.goal_cost(final, goal.expand_one(i, len(a)), alpha=alpha))
    return torch.cat(costs)


def _score_batched(
    model: BeliefModel,
    belief: Belief,
    goal: Goal,
    actions: torch.Tensor,
    alpha: float,
    rollout_batch_size: int | None,
    on_goals_done: Callable[[int, list[float]], None] | None = None,
) -> torch.Tensor:
    """Score (B, N, horizon, A) candidates across all B goals in chunks of ``rollout_batch_size``.

    Returns (B, N) costs. Packing multiple goals into one rollout batch better
    utilizes the GPU when B > 1 and ``rollout_batch_size`` exceeds N (or does
    not divide N), while keeping zero-copy ``expand_one`` views whenever a
    chunk belongs to a single goal. Calls ``on_goals_done(first_goal, best_costs)``
    whenever one or more goals finish all N candidates.
    """
    b, n, h, a_dim = actions.shape
    total = b * n                                            # total candidate rollouts this iteration
    step = rollout_batch_size or total                       # None = all B * N candidates in one batch
    flat_act = actions.reshape(total, h, a_dim)              # (B * N, horizon, A)
    costs: torch.Tensor | None = None                        # allocated on chunk 0 to match goal_cost's dtype
    done_goals = 0                                           # how many goals have all N candidates scored
    for start in range(0, total, step):
        end = min(start + step, total)
        act_chunk = flat_act[start:end]                      # (chunk, horizon, A)
        g0, g1 = start // n, (end - 1) // n                  # pure Python ints: zero GPU syncs
        if g0 == g1:                                         # whole chunk is one goal -> zero-copy expand view
            belief_chunk = belief.expand_one(g0, end - start)
            goal_chunk = goal.expand_one(g0, end - start)
        else:                                                # chunk spans multiple goals -> gather by goal index
            gid = torch.arange(start, end, device=actions.device) // n
            belief_chunk = belief.select(gid)
            goal_chunk = goal.select(gid)
        final = _rollout_belief(model, belief_chunk, act_chunk)
        chunk_costs = model.goal_cost(final, goal_chunk, alpha=alpha)
        if costs is None:
            costs = torch.empty(total, device=actions.device, dtype=chunk_costs.dtype)
        costs[start:end] = chunk_costs
        new_done = end // n
        if on_goals_done is not None and new_done > done_goals:
            # One small transfer for the goal(s) that just finished in this chunk.
            finished = costs[done_goals * n : new_done * n].reshape(new_done - done_goals, n)
            on_goals_done(done_goals, finished.min(dim=1).values.tolist())
            done_goals = new_done
    if costs is None:                                        # unreachable for valid B >= 1, N >= 1
        raise RuntimeError("no candidates were scored")
    return costs.reshape(b, n)


# --------------------------------------------------------------------- CEM


def plan_belief_cem(
    model: BeliefModel,
    belief: Belief,
    goal: Goal,
    cfg: BeliefCEMConfig | None = None,
    init_actions: torch.Tensor | None = None,
    generator: torch.Generator | Sequence[torch.Generator] | None = None,
    early_stop: Callable[[torch.Tensor], bool] | None = None,
    progress: Callable[[dict], None] | None = None,
    rollout_batch_size: int | None = None,
    batch_goals: bool = True,
) -> tuple[torch.Tensor, list[float]]:
    """Plan one action sequence per belief/goal pair with CEM over ``model.predict``.

    Args:
        model: world model implementing ``BeliefModel``.
        belief: current belief state for B episodes (e.g. from ``init_belief`` or
            updated by ``predict`` + ``correct`` in MPC).
        goal: encoded goal target for the same B episodes (from ``encode_goal``).
        cfg: CEM hyperparameters; defaults to ``BeliefCEMConfig()``.
        init_actions: optional (B, t, A) with t <= horizon to warm-start the mean
            (MPC passes the unexecuted remainder of the previous plan).
        generator: optional ``torch.Generator`` or per-goal sequence of B
            generators on the model's device for repeatable action samples.
        early_stop: optional callback called with the current means (B, horizon, A)
            after each iteration; returning True stops CEM early.
        progress: optional callback matching ``PlanReporter`` (kwm/suites/common.py).
        rollout_batch_size: max candidates per forward chunk (None = all at once).
        batch_goals: if True, pack candidates across all B goals into shared chunks
            and refit all B Gaussians in one vectorized step, using the exact same
            per-goal RNG draw order as ``batch_goals=False``.

    Returns:
        (mu, history): ``mu`` is (B, horizon, A) planned normalized actions;
        ``history`` is the mean best cost across goals at each iteration.
    """
    cfg = cfg or BeliefCEMConfig()
    if rollout_batch_size is not None and rollout_batch_size < 1:
        raise ValueError(f"rollout_batch_size must be >= 1 or None, got {rollout_batch_size}")
    n_evals = len(belief)                                    # B, number of belief/goal pairs
    if n_evals < 1:
        raise ValueError(f"belief batch size must be >= 1, got {n_evals}")
    gens = _resolve_generators(generator, n_evals)           # per-goal RNG streams (or one shared stream)
    with torch.inference_mode():                             # skips autograd and version/view tracking during search
        model.eval()                                         # deterministic dynamics and readouts (no dropout or train noise)
        device = next(model.parameters()).device             # run search wherever the model lives
        a_dim = model.cfg.model_action_dim                   # frameskip * action_dim (10 on Push-T)

        # Initialize Gaussian (mu, sigma) in normalized action space: (B, horizon, A).
        if init_actions is None:
            mu = torch.zeros(n_evals, 0, a_dim, device=device)
        else:
            if init_actions.shape[0] != n_evals:
                raise ValueError(f"init_actions batch size {init_actions.shape[0]} does not match belief batch {n_evals}")
            if init_actions.shape[1] > cfg.horizon:
                raise ValueError(f"init_actions has {init_actions.shape[1]} steps, more than horizon={cfg.horizon}")
            mu = init_actions.to(device).clone()             # never mutate caller's warm-start tensor
        if mu.shape[1] < cfg.horizon:                        # pad missing tail steps with 0 (dataset average action)
            mu = torch.cat([mu, torch.zeros(n_evals, cfg.horizon - mu.shape[1], a_dim, device=device)], dim=1)
        sigma = cfg.var_scale * torch.ones(n_evals, cfg.horizon, a_dim, device=device)

        if progress is not None:                             # start the progress clock before goal 1 runs
            progress({"start": True, "iters": cfg.opt_steps, "goals": n_evals})
        history: list[float] = []                            # mean best cost per iteration
        for it in range(cfg.opt_steps):
            if batch_goals:
                # Draw per-goal noise in the exact same order as the sequential loop so
                # batch_goals=True and batch_goals=False evaluate identical candidates.
                noise = torch.stack([
                    torch.randn(cfg.num_samples, cfg.horizon, a_dim, device=device, generator=gens[i])
                    for i in range(n_evals)
                ])                                           # (B, N, horizon, A)
                actions = noise * sigma[:, None] + mu[:, None]  # (B, N, horizon, A)
                actions[:, 0] = mu                           # candidate 0 of every goal is its current mean

                prev_cost = history[-1] if history else None

                def _report_done(first_goal: int, mins: list[float], _it: int = it, _prev: float | None = prev_cost) -> None:
                    for offset, best_val in enumerate(mins):
                        progress({"iter": _it + 1, "iters": cfg.opt_steps, "goal": first_goal + offset + 1,
                                  "goals": n_evals, "best": best_val, "prev_cost": _prev})

                costs = _score_batched(model, belief, goal, actions, cfg.alpha, rollout_batch_size,
                                       on_goals_done=_report_done if progress is not None else None)
                top = torch.argsort(costs, dim=1)[:, : cfg.topk]  # (B, topk) elite indices per goal
                elites = actions.gather(1, top[:, :, None, None].expand(-1, -1, cfg.horizon, a_dim))
                mu = elites.mean(dim=1)                      # (B, horizon, A)
                sigma = elites.std(dim=1)                    # (B, horizon, A), unbiased (n - 1) std matching DINO-WM
                best = costs.gather(1, top[:, :1]).squeeze(1).tolist()
            else:
                best = []                                    # best cost of each goal this iteration
                for i in range(n_evals):
                    noise = torch.randn(cfg.num_samples, cfg.horizon, a_dim, device=device, generator=gens[i])
                    action = noise * sigma[i] + mu[i]        # (N, horizon, A)
                    action[0] = mu[i]                        # keep current mean among candidates
                    cost = _score(model, belief, goal, i, action, cfg.alpha, rollout_batch_size)
                    top = torch.argsort(cost)[: cfg.topk]
                    best.append(cost[top[0]].item())
                    if progress is not None:
                        progress({"iter": it + 1, "iters": cfg.opt_steps, "goal": i + 1, "goals": n_evals,
                                  "best": best[-1], "prev_cost": history[-1] if history else None})
                    mu[i] = action[top].mean(dim=0)
                    sigma[i] = action[top].std(dim=0)
            history.append(float(np.mean(best)))
            if early_stop is not None and early_stop(mu):
                if progress is not None:
                    progress({"early_stop": it + 1})
                break
    # Clone outside inference_mode so callers with autograd enabled can pass mu straight into the model.
    return mu.clone(), history


# --------------------------------------------------------------------- MPC


@torch.inference_mode()
def plan_belief_mpc(
    model: BeliefModel,
    env: BeliefPlanningEnv,
    obs_0: Mapping[str, torch.Tensor],
    obs_goal: Mapping[str, torch.Tensor],
    cfg: BeliefCEMConfig | None = None,
    n_taken_actions: int = 5,
    max_replans: int | None = None,
    generator: torch.Generator | Sequence[torch.Generator] | None = None,
    init_generator: torch.Generator | Sequence[torch.Generator] | None = None,
    goal_generator: torch.Generator | None = None,
    early_stop: Callable[[torch.Tensor], bool] | None = None,
    progress: Callable[[dict], None] | None = None,
    rollout_batch_size: int | None = None,
    batch_goals: bool = True,
) -> dict[str, np.ndarray]:
    """Receding-horizon MPC with persistent predict/correct belief filtering.

    Initializes the belief from ``obs_0`` and encodes ``obs_goal`` once. On each
    replan: runs ``plan_belief_cem`` from the current belief, executes the first
    ``n_taken_actions`` chunks in ``env``, updates the belief through
    ``predict`` + ``correct`` for every executed chunk and its resulting
    observation, and warm-starts the next replan from the unexecuted tail.

    Pass separate ``init_generator`` / ``goal_generator`` / ``generator``
    (or per-goal sequences) so ``init_belief``, ``encode_goal``, and CEM action
    sampling each have independent, batch-size-invariant RNG streams.

    Success is sticky: an episode counts as solved if it met the test after any
    replan, and receives normalized zero env actions on subsequent replans.

    Returns ``{"success": (B,) bool, "replans_to_success": (B,) float,
    "replans": int, "plans": (replans, B, horizon, A) float32}``, matching
    ``kwm.models.dino_wm.planning.plan_mpc``.
    """
    cfg = cfg or BeliefCEMConfig()
    if n_taken_actions < 1 or n_taken_actions > cfg.horizon:
        raise ValueError(f"n_taken_actions must be in [1, horizon={cfg.horizon}], got {n_taken_actions}")
    if max_replans is not None and max_replans < 1:          # 0 replans would execute nothing and leave env unstepped
        raise ValueError(f"max_replans must be >= 1 or None, got {max_replans}")
    model.eval()                                             # deterministic init_belief, predict, and correct
    init_gen = generator if init_generator is None else init_generator
    goal_gen = (generator if isinstance(generator, torch.Generator) else None) if goal_generator is None else goal_generator
    belief = model.init_belief(obs_0, generator=init_gen)    # K_0 (or frame 0 for DinoWM)
    goal = model.encode_goal(obs_goal, generator=goal_gen)   # encoded once for all replans
    n_evals = len(belief)                                    # B, number of episodes
    is_success = np.zeros(n_evals, dtype=bool)
    replans_to_success = np.full(n_evals, np.inf)            # inf = not solved yet
    memo: torch.Tensor | None = None                         # unexecuted tail of the previous plan
    zero_action = _normalized_zero_action(model)             # (model_action_dim,)
    plans = []                                               # each replan's CEM mean, (B, horizon, A)

    it = 0
    while not is_success.all() and (max_replans is None or it < max_replans):
        cem_progress = None if progress is None else (lambda d, r=it + 1: progress({**d, "replan": r}))
        actions, _ = plan_belief_cem(
            model, belief, goal, cfg, init_actions=memo, generator=generator,
            early_stop=early_stop, progress=cem_progress,
            rollout_batch_size=rollout_batch_size, batch_goals=batch_goals,
        )
        plans.append(actions.detach().float().cpu().numpy())
        taken = actions[:, :n_taken_actions].clone()         # (B, n_taken, A)
        # Episodes that already succeeded stand still (normalized zero env action).
        taken[torch.as_tensor(is_success, device=taken.device)] = zero_action.to(taken.device)
        memo = actions[:, n_taken_actions:]                  # empty when n_taken_actions == horizon
        step_obs = env.execute_steps(taken)                  # {"visual": (B, n_taken, ...), "proprio": (B, n_taken, D_p)}
        got_steps = step_obs["proprio"].shape[1]
        if got_steps != taken.shape[1]:
            raise ValueError(f"env.execute_steps returned {got_steps} frames for {taken.shape[1]} executed chunks")
        # Step the predict/correct filter across every executed chunk and its observation.
        for j in range(taken.shape[1]):
            belief = model.predict(belief, taken[:, j])
            obs_j = {k: v[:, j : j + 1] for k, v in step_obs.items()}  # keep length-1 time axis for correct()
            belief = model.correct(belief, obs_j)
        newly = env.success() & ~is_success
        replans_to_success[newly] = it + 1                   # 1-based replan count of first success
        is_success |= newly                                  # sticky success
        if progress is not None:
            progress({"replan_done": it + 1, "solved": int(is_success.sum()), "newly": int(newly.sum()),
                      "goals": n_evals})
        it += 1
    plans_arr = np.stack(plans) if plans else np.zeros((0, n_evals, cfg.horizon, model.cfg.model_action_dim), np.float32)
    return {"success": is_success, "replans_to_success": replans_to_success, "replans": it, "plans": plans_arr}


def _normalized_zero_action(model: BeliefModel) -> torch.Tensor:
    """A zero env action in model units: (0 - mean) / std, repeated frameskip times."""
    # Because actions are z-scored, "don't move" is not 0 in model units.
    per_step = (0.0 - PUSHT_STATS["action_mean"]) / PUSHT_STATS["action_std"]
    if per_step.numel() != model.cfg.action_dim:             # Push-T statistics are for 2-D actions only
        per_step = torch.zeros(model.cfg.action_dim)
    return per_step.repeat(model.cfg.frameskip)              # (2,) -> (10,)
