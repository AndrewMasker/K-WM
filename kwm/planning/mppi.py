from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kwm.planning.base import Planner
from kwm.registry import COSTS, PLANNERS


@dataclass
class MPPIConfig:
    name: str = "mppi"
    candidates: int = 300
    iters: int = 30
    worlds: int = 4
    horizon: int = 5
    temperature: float = 1.0
    init_std: float = 1.0
    cost: Any = field(default_factory=lambda: {"name": "feature_goal"})

    def __post_init__(self):
        self.cost = COSTS.parse(self.cost)


@PLANNERS.register("mppi", MPPIConfig)
class MPPI(Planner):
    """STUB: the smoother alternative to CEM named in the overview."""

    def __init__(self, cfg: MPPIConfig):
        self.cfg = cfg

    def plan(self, model, belief, goal, prev_plan=None, generator=None):
        raise NotImplementedError("MPPI is not written yet; use planner=cem")
