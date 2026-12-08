"""Saved Push-T episodes: one small .npz per goal and planning mode, enough to rebuild the episode.

The plan and viz suites write them into the eval run's results folder alongside ``results.json`` and ``config.yaml``::

    results/dino_wm_pusht_plan_20261129_150000/results.json
    results/dino_wm_pusht_plan_20261129_150000/config.yaml
    results/dino_wm_pusht_plan_20261129_150000/goal07_open_loop.npz
    results/dino_wm_pusht_plan_20261129_150000/goal07_mpc.npz

What is in a file (T = env steps executed, R = replans; units in brackets):

====================  ============  =============================================
key                   shape         what it is
====================  ============  =============================================
goal_index            ()            index in the plan suite's goal set (seed 99)
mode                  ()            "open_loop" or "mpc"
seed                  ()            the env seed the episode was replayed with
init_state            (7,)          start state [agent x, y, T x, y, T angle, agent vx, vy] (board px, 512 board)
goal_state            (7,)          the state the success test compares against
goal_actions          (25, 2)       dataset actions from start to goal (env units: px / 100, relative)
actions               (T, 2)        actions executed (env units), zeros after an MPC success
states                (T + 1, 7)    state at every frame: index 0 is the start, t is after t actions
replan_starts         (R,)          env step at which each replan's actions begin
plans                 (R, H, A)     each replan's full CEM mean (normalized model units, H = 5, A = 10)
plans_env             (R, H*5, 2)   the same plans in env units; only the first chunks_per_replan * 5 were executed
success               ()            the suite's success flag (sticky for MPC)
state_dist            ()            norm of goal_state - final state
env                   ()            JSON of the env settings (render_size, with_velocity, with_target)
====================  ============  =============================================

Two ways back to pictures:

- ``replay(ep)`` re-runs ``init_state`` + ``actions`` in the simulator, which is
  deterministic, so it gives the exact frames and states of the episode (and
  ``replay(ep, goal=True)`` the goal segment, whose last frame is the goal image).
  Pass ``render_size=512`` for full-resolution figures.
- ``ep["states"]`` directly, for trails and pose plots, with no simulator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

STATE_FIELDS = ("agent_x", "agent_y", "t_x", "t_y", "t_angle", "agent_vx", "agent_vy")  # columns of a state


def save_episode(path: Path, **arrays: Any) -> Path:
    """Write one episode (the keys in the module docstring) to ``path`` as an uncompressed .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return path


def load_episode(path: str | Path) -> dict[str, Any]:
    """Read an episode back: arrays stay arrays, 0-d entries become plain Python values, ``env`` a dict."""
    with np.load(path, allow_pickle=False) as f:
        ep = {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}
    ep["env"] = json.loads(ep["env"])
    return ep


def replay(ep: Mapping[str, Any], goal: bool = False, render_size: int | None = None) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Re-run a saved episode in the simulator. Returns obs {"visual": (T + 1, S, S, 3), "proprio"} and states (T + 1, 7).

    goal=True replays the dataset segment instead, so frame -1 is the goal image.
    render_size overrides the saved one (224), e.g. 512 for figures; the physics is unchanged.
    """
    from kwm.envs.pusht import PushTEnv

    settings = dict(ep["env"])
    if render_size is not None:
        settings["render_size"] = render_size
    env = PushTEnv(**settings)
    return env.rollout(int(ep["seed"]), ep["init_state"], ep["goal_actions"] if goal else ep["actions"])


def env_settings(env_cfg: Mapping[str, Any]) -> str:
    """The env config keys ``PushTEnv`` takes, as the JSON string stored under ``env``."""
    return json.dumps({k: env_cfg[k] for k in ("render_size", "with_velocity", "with_target") if k in env_cfg})
