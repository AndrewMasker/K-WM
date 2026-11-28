"""Environment interface plus Push-T (see docs/experiments/dino_wm_comparison.md).

The plan suite drives a *batch* of B episodes at once, one per goal. Each
episode is an independent board, stepped one after another in this process.
The simulator is cheap next to the world model, so DINO-WM's subprocess vector
env is not needed here.

Units: everything that crosses this interface is in the **env's own units**
(for Push-T: actions are pusher offsets / 100, states are board pixels). The
world model's normalization lives with the model and the plan suite, not here.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence

import numpy as np


class BatchEnv(Protocol):
    """A batch of B episodes the plan suite can reset, step and score."""

    n: int

    def prepare(self, seeds: Sequence[int], init_states: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset episode i to init_states[i]. Returns obs {key: (B, ...)} and states (B, D)."""
        ...

    def rollout(self, seeds: Sequence[int], init_states: np.ndarray, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset, then run actions (B, T, A). Returns obs {key: (B, T + 1, ...)} and states (B, T + 1, D)."""
        ...

    def step(self, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Continue every episode from where it is with actions (B, T, A). Returns obs and states of all T steps."""
        ...

    def eval_state(self, goal_states: np.ndarray, cur_states: np.ndarray) -> dict[str, np.ndarray]:
        """Per-episode metrics, e.g. {"success": (B,) bool, "state_dist": (B,)}."""
        ...


class SerialBatchEnv:
    """B copies of a single-episode env, stepped in a loop."""

    def __init__(self, make_one, n: int):
        self.envs = [make_one() for _ in range(n)]
        self.n = n

    @staticmethod
    def _stack(items: list[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {k: np.stack([it[k] for it in items]) for k in items[0]}

    def prepare(self, seeds, init_states):
        out = [env.prepare(int(s), st) for env, s, st in zip(self.envs, seeds, init_states)]
        return self._stack([o for o, _ in out]), np.stack([s for _, s in out])

    def rollout(self, seeds, init_states, actions):
        out = [env.rollout(int(s), st, a) for env, s, st, a in zip(self.envs, seeds, init_states, actions)]
        return self._stack([o for o, _ in out]), np.stack([s for _, s in out])

    def step(self, actions):
        obs_all, states_all = [], []
        for env, acts in zip(self.envs, actions):
            obs, states = [], []
            for a in acts:
                o, s = env.step(a)
                obs.append(o)
                states.append(s)
            obs_all.append(self._stack(obs))
            states_all.append(np.stack(states))
        return self._stack(obs_all), np.stack(states_all)

    def eval_state(self, goal_states, cur_states):
        per = [self.envs[0].eval_state(g, c) for g, c in zip(goal_states, cur_states)]
        return {k: np.array([p[k] for p in per]) for k in per[0]}


def make_env(cfg: Mapping[str, Any], n: int) -> BatchEnv:
    """Build a batch of n episodes from a suite's ``env`` config (configs/suite/plan.yaml)."""
    name = cfg["name"]
    if name == "pusht":
        from .pusht import PushTEnv

        kwargs = {k: cfg[k] for k in ("render_size", "with_velocity", "with_target") if k in cfg}
        return SerialBatchEnv(lambda: PushTEnv(**kwargs), n)
    raise ValueError(f"unknown env {name!r}")
