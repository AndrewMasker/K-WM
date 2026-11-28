"""Environments for the plan suite. Observations come back already encoded as tokens."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from torch import Tensor

from kwm.data.spec import ModalitySpec
from kwm.registry import ENVS
from kwm.types import Obs


@dataclass
class EpisodeStart:
    obs: Obs                 # modality -> (1, N, d)
    goal_obs: Obs
    goal_state: Tensor       # (s,)
    goal_proprio: Tensor     # (p,)
    state: Tensor


class Env(ABC):
    @abstractmethod
    def reset(self, goal_index: int) -> EpisodeStart: ...

    @abstractmethod
    def step(self, action: Tensor) -> tuple[Obs, Tensor]:
        """Execute one action chunk (chunk, d_a); returns (obs, state)."""

    @abstractmethod
    def evaluate(self, state: Tensor, goal_state: Tensor) -> dict[str, float]:
        """At least ``success`` (0 or 1) and ``state_dist``."""


@dataclass
class SyntheticEnvConfig:
    name: str = "synthetic"
    modalities: dict[str, ModalitySpec] = field(default_factory=lambda: {"image": ModalitySpec(16, 32)})
    state_dim: int = 5
    proprio_dim: int = 2
    action_dim: int = 2
    success_dist: float = 0.5
    seed: int = 0


@ENVS.register("synthetic", SyntheticEnvConfig)
class SyntheticEnv(Env):
    """A point that moves with the mean action, seen through a fixed random projection."""

    def __init__(self, cfg: SyntheticEnvConfig):
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed)
        self.proj = {m: torch.randn(cfg.state_dim, s.n_tokens * s.dim, generator=g) for m, s in cfg.modalities.items()}
        self.state = torch.zeros(cfg.state_dim)

    def _obs(self, s: Tensor) -> Obs:
        return {m: torch.tanh(s @ p).reshape(1, self.cfg.modalities[m].n_tokens, -1) for m, p in self.proj.items()}

    def reset(self, goal_index: int) -> EpisodeStart:
        g = torch.Generator().manual_seed(self.cfg.seed * 1000 + goal_index)
        self.state = torch.randn(self.cfg.state_dim, generator=g) * 0.5
        goal = self.state.clone()
        goal[: self.cfg.action_dim] += torch.randn(self.cfg.action_dim, generator=g) * 0.5
        return EpisodeStart(self._obs(self.state), self._obs(goal), goal, goal[: self.cfg.proprio_dim], self.state)

    def step(self, action: Tensor) -> tuple[Obs, Tensor]:
        self.state = self.state.clone()
        self.state[: self.cfg.action_dim] += 0.1 * action.mean(0).cpu()
        return self._obs(self.state), self.state

    def evaluate(self, state: Tensor, goal_state: Tensor) -> dict[str, float]:
        dist = (state - goal_state).norm().item()
        return {"success": float(dist < self.cfg.success_dist), "state_dist": dist}


@dataclass
class PushTEnvConfig:
    name: str = "pusht"
    encoder: str = "dinov2_vits14"
    goal_source: str = "dset"        # DINO-WM: goals replayed from validation segments
    goal_horizon: int = 5            # goal_H: 5 chunks = 25 env steps
    success_pos: float = 20.0        # norm over (agent x, agent y, T x, T y)
    success_angle: float = 0.3490658503988659   # pi / 9


@ENVS.register("pusht", PushTEnvConfig)
class PushTEnv(Env):
    """STUB: DINO-WM's Push-T simulator wrapper, encoding each frame with the frozen encoder."""

    def __init__(self, cfg: PushTEnvConfig):
        raise NotImplementedError("Push-T environment wrapper is not written yet")

    def reset(self, goal_index):  # pragma: no cover
        raise NotImplementedError

    def step(self, action):  # pragma: no cover
        raise NotImplementedError

    def evaluate(self, state, goal_state):  # pragma: no cover
        raise NotImplementedError
