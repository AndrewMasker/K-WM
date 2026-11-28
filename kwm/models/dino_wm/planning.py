"""DINO-WM's planner: CEM over action sequences inside receding-horizon MPC.

Ported from gaoyuezhou/dino_wm@0a9492f: planning/cem.py, planning/mpc.py and
planning/objectives.py (MIT licence, see LICENSE_DINO_WM). Settings are those
of conf/plan_pusht.yaml.

This is deliberately DINO-WM-specific and kept next to the model, so the
baseline can be reproduced exactly. The shared planner in kwm/planning/ is
separate and is the one both methods use in the matched comparison.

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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

import numpy as np
import torch

from .model import PUSHT_STATS, DinoWM


@dataclass
class CEMConfig:
    """conf/plan_pusht.yaml, planner.sub_planner and objective."""

    horizon: int = 5
    topk: int = 30
    num_samples: int = 300
    var_scale: float = 1.0
    opt_steps: int = 30
    alpha: float = 1.0      # proprio weight in the cost
    # Not in DINO-WM: score the num_samples candidates in batches of this
    # size to bound GPU memory (None = all at once, as DINO-WM does). The
    # plans are the same either way; only peak memory and speed change.
    chunk_size: int | None = 100


def objective_last(z_obs_pred: Mapping[str, torch.Tensor], z_obs_goal: Mapping[str, torch.Tensor], alpha: float = 1.0) -> torch.Tensor:
    """DINO-WM's ``objective_fn_last``: cost per candidate, shape (B,).

    z_obs_pred: {"visual": (B, T, P, 384), "proprio": (B, T, 10)} from a rollout.
    z_obs_goal: the same keys with T = 1, from ``model.encode_obs(goal_obs)``.
    """
    def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return ((a - b) ** 2).mean(dim=tuple(range(1, a.dim())))

    loss_visual = mse(z_obs_pred["visual"][:, -1:], z_obs_goal["visual"])
    loss_proprio = mse(z_obs_pred["proprio"][:, -1:], z_obs_goal["proprio"])
    return loss_visual + alpha * loss_proprio


def _repeat(obs: Mapping[str, torch.Tensor], i: int, n: int) -> dict[str, torch.Tensor]:
    """Take batch element i of every tensor and repeat it n times."""
    return {k: v[i : i + 1].expand(n, *v.shape[1:]) for k, v in obs.items()}


def _score(model: DinoWM, obs_0, z_goal, i: int, action: torch.Tensor, cfg: CEMConfig) -> torch.Tensor:
    """Cost of each candidate in ``action`` (N, horizon, A) for start/goal pair i, in chunks."""
    costs = []
    for a in action.split(cfg.chunk_size or len(action)):
        z_obs, _ = model.rollout(_repeat(obs_0, i, len(a)), a)
        costs.append(objective_last(z_obs, _repeat(z_goal, i, len(a)), cfg.alpha))
    return torch.cat(costs)


@torch.no_grad()
def plan_cem(
    model: DinoWM,
    obs_0: Mapping[str, torch.Tensor],
    obs_goal: Mapping[str, torch.Tensor],
    cfg: CEMConfig | None = None,
    init_actions: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    early_stop: Callable[[torch.Tensor], bool] | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Plan one action sequence per start/goal pair (planning/cem.py:65-123).

    obs_0, obs_goal: observation dicts with one frame each, batch B.
    init_actions: (B, t, A) with t <= horizon to warm-start the mean (MPC
        passes the unexecuted remainder of the previous plan).
    early_stop: called with the current means (B, horizon, A) after every
        iteration; returning True ends the search (DINO-WM's simulator check).

    Returns the means (B, horizon, A), normalized actions, and the best cost
    found at each iteration, averaged over the batch.
    """
    cfg = cfg or CEMConfig()
    model.eval()
    device = next(model.parameters()).device
    a_dim = model.cfg.model_action_dim
    n_evals = obs_0["proprio"].shape[0]

    # init_mu_sigma: mean is the warm start padded with zeros, std var_scale.
    mu = torch.zeros(n_evals, 0, a_dim, device=device) if init_actions is None else init_actions.to(device)
    if mu.shape[1] < cfg.horizon:
        mu = torch.cat([mu, torch.zeros(n_evals, cfg.horizon - mu.shape[1], a_dim, device=device)], dim=1)
    sigma = cfg.var_scale * torch.ones(n_evals, cfg.horizon, a_dim, device=device)

    z_goal = model.encode_obs(obs_goal)
    history: list[float] = []
    for _ in range(cfg.opt_steps):
        best = []
        for i in range(n_evals):
            noise = torch.randn(cfg.num_samples, cfg.horizon, a_dim, device=device, generator=generator)
            action = noise * sigma[i] + mu[i]
            action[0] = mu[i]  # keep the current mean among the candidates
            cost = _score(model, obs_0, z_goal, i, action, cfg)
            top = torch.argsort(cost)[: cfg.topk]
            best.append(cost[top[0]].item())
            mu[i] = action[top].mean(dim=0)
            sigma[i] = action[top].std(dim=0)
        history.append(float(np.mean(best)))
        if early_stop is not None and early_stop(mu):
            break
    return mu, history


class PlanningEnv(Protocol):
    """What ``plan_mpc`` needs from an environment (a batch of B episodes).

    Push-T itself is not in this package: DINO-WM's env/pusht needs pymunk
    and its own wrapper, and kwm/envs/ is where an env belongs.
    """

    def execute(self, actions: torch.Tensor) -> Mapping[str, torch.Tensor]:
        """Run (B, t, frameskip * action_dim) normalized actions from the current
        states and return the final observation dict (one frame, model inputs)."""
        ...

    def success(self) -> np.ndarray:
        """(B,) bool: has each episode met the success test in its current state."""
        ...


@torch.no_grad()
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

    Returns {"success": (B,) bool, "replans_to_success": (B,) float, inf if
    never, "replans": number of replans run}.
    """
    cfg = cfg or CEMConfig()
    n_evals = obs_0["proprio"].shape[0]
    is_success = np.zeros(n_evals, dtype=bool)
    replans_to_success = np.full(n_evals, np.inf)
    cur_obs, memo = obs_0, None
    zero_action = _normalized_zero_action(model)

    it = 0
    while not is_success.all() and (max_replans is None or it < max_replans):
        actions, _ = plan_cem(model, cur_obs, obs_goal, cfg, init_actions=memo, generator=generator, early_stop=early_stop)
        taken = actions[:, :n_taken_actions].clone()
        taken[torch.as_tensor(is_success, device=taken.device)] = zero_action.to(taken.device)
        memo = actions[:, n_taken_actions:]
        cur_obs = env.execute(taken)
        newly = env.success() & ~is_success
        replans_to_success[newly] = it + 1
        is_success |= newly
        it += 1
    return {"success": is_success, "replans_to_success": replans_to_success, "replans": it}


def _normalized_zero_action(model: DinoWM) -> torch.Tensor:
    """A zero env action in model units: (0 - mean) / std, repeated frameskip times."""
    per_step = (0.0 - PUSHT_STATS["action_mean"]) / PUSHT_STATS["action_std"]
    if per_step.numel() != model.cfg.action_dim:
        per_step = torch.zeros(model.cfg.action_dim)
    return per_step.repeat(model.cfg.frameskip)
