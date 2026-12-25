"""Environment interface plus Push-T (see docs/experiments/dino_wm_comparison.md).

The plan suite drives a *batch* of B episodes at once, one per goal. Each
episode is an independent board, stepped one after another in this process.
The simulator is cheap next to the world model, so DINO-WM's subprocess vector
env is not needed here.

Units: everything that crosses this interface is in the **env's own units**
(for Push-T: actions are pusher offsets / 100, states are board pixels). The
world model's normalization lives with the model and the plan suite, not here.

Shapes use B for the number of episodes (one per goal), T for steps, A for
the env action width (2 on Push-T) and D for the state width (7 on Push-T).
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence

import numpy as np


class BatchEnv(Protocol):
    """A batch of B episodes the plan suite can reset, step and score.

    A ``typing.Protocol``: any class with these attributes and methods
    satisfies it, without inheriting from it. ``SerialBatchEnv`` is the one
    implementation so far.
    """

    n: int  # number of episodes in the batch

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
    """B copies of a single-episode env, stepped in a loop.

    Args:
        make_one: a zero-argument function that builds one env (e.g. ``PushTEnv``).
        n: how many episodes, B.

    Each method calls the same method on every env and stacks the results
    along a new leading batch axis.
    """

    def __init__(self, make_one, n: int):
        """Build ``n`` independent envs with ``make_one()``; see the class docstring."""
        if n < 1:                                   # empty batch env has no elements to stack or score
            raise ValueError(f"n must be >= 1; got {n}")
        self.envs = [make_one() for _ in range(n)]  # one simulator per episode
        self.n = n                                  # B

    @staticmethod
    def _stack(items: list[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
        """[{key: x_0}, {key: x_1}, ...] -> {key: stack([x_0, x_1, ...])}, a new axis 0."""
        return {k: np.stack([it[k] for it in items]) for k in items[0]}

    def prepare(self, seeds, init_states):
        """Reset episode i to init_states[i]; see ``BatchEnv.prepare``."""
        # A list of B (obs, state) pairs
        out = [env.prepare(int(s), st) for env, s, st in zip(self.envs, seeds, init_states, strict=True)]
        return self._stack([o for o, _ in out]), np.stack([s for _, s in out])

    def rollout(self, seeds, init_states, actions):
        """Reset and replay actions (B, T, A); see ``BatchEnv.rollout``."""
        # B (obs, states) pairs, each with T + 1 steps
        out = [env.rollout(int(s), st, a) for env, s, st, a in zip(self.envs, seeds, init_states, actions, strict=True)]
        return self._stack([o for o, _ in out]), np.stack([s for _, s in out])

    def step(self, actions):
        """Continue each episode with its own actions (B, T, A); see ``BatchEnv.step``."""
        if len(actions) > 0 and len(actions[0]) == 0:            # step() returns T frames after stepping; T=0 has no obs template
            raise ValueError("actions must have at least 1 step (T >= 1), got T=0")
        obs_all, states_all = [], []                             # one entry per episode
        for env, acts in zip(self.envs, actions, strict=True):   # episode i with its own (T, A) actions
            obs, states = [], []                                 # this episode, one entry per step
            for a in acts:                                       # step through the T actions
                o, s = env.step(a)                               # continue from wherever this episode currently is
                obs.append(o)                                    # frame and proprio after the step
                states.append(s)                                 # state after the step
            obs_all.append(self._stack(obs))                     # {key: (T, ...)} for this episode
            states_all.append(np.stack(states))                  # (T, D) for this episode
        return self._stack(obs_all), np.stack(states_all)

    def eval_state(self, goal_states, cur_states):
        """Success test per episode. eval_state is a staticmethod, so envs[0] can score every episode."""
        # A list of B {"success", "state_dist"} dicts
        per = [self.envs[0].eval_state(g, c) for g, c in zip(goal_states, cur_states, strict=True)]
        return {k: np.array([p[k] for p in per]) for k in per[0]}


def make_env(cfg: Mapping[str, Any], n: int) -> BatchEnv:
    """Build a batch of n episodes from a suite's ``env`` config (configs/suite/plan.yaml)."""
    name = cfg["name"]                         # e.g. "pusht"
    if name == "pusht":                        # the only env so far
        from .pusht import PushTEnv

        # Every key but these two goes to PushTEnv; goal_horizon is the suite's.
        kwargs = {k: v for k, v in cfg.items() if k not in ("name", "goal_horizon")}
        unknown = set(kwargs) - {"render_size", "with_velocity", "with_target"}
        if unknown:                            # a key nothing would read: fail instead of ignoring it
            raise ValueError(f"suite.env has keys PushTEnv does not take: {sorted(unknown)}")
        return SerialBatchEnv(lambda: PushTEnv(**kwargs), n)
    raise ValueError(f"unknown env {name!r}")  # a typo in suite.env.name, or an env not added yet
