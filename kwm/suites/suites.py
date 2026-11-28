"""Eval suites chosen by name: diagnostics and plan (see docs/subsystems/diagnostics.md and docs/subsystems/planning.md).

The plan suite reproduces DINO-WM's Push-T planning protocol
(gaoyuezhou/dino_wm@0a9492f, plan.py: PlanWorkspace, planning/evaluator.py):

1. **Goals.** Seed everything with 99. For each of 50 goals, pick a random
   validation episode and a random offset with Python's ``random`` in the same
   order DINO-WM does, so the goal set is the same one the paper used. Take the
   state at that offset and the next 5 x 5 = 25 dataset actions.
2. **Start and goal frames.** Replay those 25 actions in the simulator from
   that state. The first rendered frame is the start, the last is the goal
   image and the last state is the goal state. The goal is therefore
   reachable in 25 env steps.
3. **Plan and score.**
   - ``open_loop``: one CEM plan of 5 model steps, executed in full; success is
     judged on the final state. Paper: 0.86 (Table 8).
   - ``mpc``: replan from the latest frame after every 5 model steps, judging
     success after each replan, sticky. DINO-WM has no replan cap
     (paper: 0.90); ``max_replans`` sets one.

Every execution replays all actions so far from the episode's start state, as
DINO-WM's evaluator does, so the simulator sees exactly the same sequence.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kwm.data.datasets import PushTTrajectories
from kwm.envs.base import BatchEnv, make_env
from kwm.models.dino_wm.encoder import preprocess_frames
from kwm.models.dino_wm.model import PUSHT_STATS
from kwm.models.dino_wm.planning import CEMConfig, plan_cem, plan_mpc
from kwm.registry import register_suite


# ----------------------------------------------------------------- goals


def sample_goal_segments(trajs: PushTTrajectories, n_goals: int, traj_len: int, frameskip: int, goal_h: int):
    """plan.py: sample_traj_segment_from_dset. Uses Python's global ``random``; seed it first.

    Returns start states (n, 7) in board units and the normalized dataset
    actions (n, goal_h * frameskip, 2) between start and goal.
    """
    if max(trajs.seq_lengths) < traj_len:
        raise ValueError("no validation episode is long enough for the goal horizon")
    states, actions = [], []
    for _ in range(n_goals):
        max_offset = -1
        while max_offset < 0:  # resample episodes that are too short
            traj_id = random.randint(0, len(trajs) - 1)
            max_offset = trajs.seq_lengths[traj_id] - traj_len
        offset = random.randint(0, max_offset)
        states.append(trajs.states[traj_id, offset].numpy())
        actions.append(trajs.actions[traj_id, offset : offset + frameskip * goal_h])
    return np.stack(states), torch.stack(actions)


# --------------------------------------------------------- units helpers


def denormalize_actions(actions: torch.Tensor, frameskip: int) -> np.ndarray:
    """Model actions (B, T, frameskip * 2) -> env actions (B, T * frameskip, 2), dataset units."""
    b, t, _ = actions.shape
    a = actions.detach().cpu().reshape(b, t * frameskip, -1)
    return (a * PUSHT_STATS["action_std"] + PUSHT_STATS["action_mean"]).numpy()


def model_obs(env_obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Env obs {"visual": (B, H, W, 3) uint8, "proprio": (B, 4)} -> one-frame model obs."""
    proprio = torch.as_tensor(env_obs["proprio"], dtype=torch.float32)
    proprio = (proprio - PUSHT_STATS["proprio_mean"]) / PUSHT_STATS["proprio_std"]
    visual = preprocess_frames(torch.as_tensor(env_obs["visual"]))
    return {"visual": visual[:, None].to(device), "proprio": proprio[:, None].to(device)}


class ReplayFromStart:
    """The MPC loop's view of the env: execute appends actions and replays all of them from the start."""

    def __init__(self, env: BatchEnv, seeds, init_states, goal_states, frameskip, device):
        self.env, self.seeds, self.init_states, self.goal_states = env, seeds, init_states, goal_states
        self.frameskip, self.device = frameskip, device
        self.actions = np.zeros((env.n, 0, 2), dtype=np.float32)
        self.cur_states = init_states

    def execute(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        self.actions = np.concatenate([self.actions, denormalize_actions(actions, self.frameskip)], axis=1)
        obs, states = self.env.rollout(self.seeds, self.init_states, self.actions)
        self.cur_states = states[:, -1]
        return model_obs({k: v[:, -1] for k, v in obs.items()}, self.device)

    def success(self) -> np.ndarray:
        return self.env.eval_state(self.goal_states, self.cur_states)["success"]

    def early_stop(self, mu: torch.Tensor) -> bool:
        """DINO-WM's simulator check: would the current CEM mean solve every episode from here?"""
        _, states = self.env.rollout(self.seeds, self.cur_states, denormalize_actions(mu, self.frameskip))
        return bool(self.env.eval_state(self.goal_states, states[:, -1])["success"].all())


# ------------------------------------------------------------------ suites


@register_suite("plan")
def plan_suite(cfg, model, device: torch.device) -> dict[str, Any]:
    """Run DINO-WM's Push-T planning eval. ``cfg`` is the whole eval config."""
    s, p = cfg.suite, cfg.planner
    if p.name != "dino_wm_cem":
        raise ValueError("the plan suite currently runs DINO-WM's own planner (planner=dino_wm_cem)")
    frameskip = model.cfg.frameskip
    goal_h = s.env.goal_horizon
    n = s.n_goals

    # DINO-WM's utils.seed(99): python, numpy and torch.
    random.seed(s.seed)
    np.random.seed(s.seed)
    torch.manual_seed(s.seed)

    val = PushTTrajectories(Path(cfg.data.root) / "val")
    init_states, data_actions = sample_goal_segments(val, n, frameskip * goal_h + 1, frameskip, goal_h)
    seeds = [s.seed * i + 1 for i in range(n)]  # plan.py:132
    env = make_env(s.env, n)
    obs, states = env.rollout(seeds, init_states, denormalize_actions(data_actions.reshape(n, goal_h, -1), frameskip))
    goal_states = states[:, -1]
    obs_0 = model_obs({k: v[:, 0] for k, v in obs.items()}, device)
    obs_g = model_obs({k: v[:, -1] for k, v in obs.items()}, device)

    cem = CEMConfig(horizon=p.horizon, topk=p.topk, num_samples=p.num_samples, var_scale=p.var_scale,
                    opt_steps=p.opt_steps, alpha=p.alpha, chunk_size=p.get("chunk_size", 100))
    model.eval()
    results: dict[str, Any] = {"n_goals": n, "seed": s.seed, "planner": dict(p)}

    if "open_loop" in s.modes:
        t0 = time.time()
        runner = ReplayFromStart(env, seeds, init_states, goal_states, frameskip, device)
        early = runner.early_stop if s.sim_early_stop else None
        mu, _ = plan_cem(model, obs_0, obs_g, cem, early_stop=early)
        runner.execute(mu)
        m = env.eval_state(goal_states, runner.cur_states)
        results["open_loop"] = _summary(m, time.time() - t0)
        print(f"open-loop success {results['open_loop']['success_rate']:.3f}")

    if "mpc" in s.modes:
        t0 = time.time()
        runner = ReplayFromStart(env, seeds, init_states, goal_states, frameskip, device)
        out = plan_mpc(model, runner, obs_0, obs_g, cem, n_taken_actions=s.chunks_per_replan,
                       max_replans=s.max_replans, early_stop=runner.early_stop if s.sim_early_stop else None)
        m = env.eval_state(goal_states, runner.cur_states)
        m["success"] = out["success"]  # sticky: success at any replan counts
        res = _summary(m, time.time() - t0)
        res["replans"] = out["replans"]
        res["replans_to_success"] = [None if np.isinf(r) else int(r) for r in out["replans_to_success"]]
        results["mpc"] = res
        print(f"MPC success {res['success_rate']:.3f} after {out['replans']} replans")
    return results


def _summary(metrics: dict[str, np.ndarray], seconds: float) -> dict[str, Any]:
    return {
        "success_rate": float(np.mean(metrics["success"])),
        "mean_state_dist": float(np.mean(metrics["state_dist"])),
        "success": [bool(x) for x in metrics["success"]],
        "state_dist": [float(x) for x in metrics["state_dist"]],
        "seconds": seconds,
    }


@register_suite("diagnostics")
def diagnostics_suite(cfg, model, device: torch.device) -> dict[str, Any]:
    raise NotImplementedError("the diagnostics suite is not written yet (docs/subsystems/diagnostics.md)")
