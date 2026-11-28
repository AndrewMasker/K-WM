"""CEM over action chunks, scored on shared sampled worlds (docs/subsystems/planning.md)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from torch import Tensor

from kwm.planning.base import Planner
from kwm.planning.costs import Goal
from kwm.registry import COSTS, PLANNERS, build
from kwm.types import Belief


@dataclass
class CEMConfig:
    name: str = "cem"
    candidates: int = 300
    elites: int = 30
    iters: int = 30                  # DINO-WM's Push-T planner; 4 is the ablation
    worlds: int = 4                  # sampled futures per candidate, shared by all candidates
    horizon: int = 5                 # action chunks
    init_std: float = 1.0
    min_std: float = 0.05
    action_low: float = -1.0         # clamp to the range seen in training
    action_high: float = 1.0
    beta: float = 0.0                # cost = mean + beta * std over worlds
    cost: Any = field(default_factory=lambda: {"name": "feature_goal"})

    def __post_init__(self):
        self.cost = COSTS.parse(self.cost)


@PLANNERS.register("cem", CEMConfig)
class CEM(Planner):
    def __init__(self, cfg: CEMConfig):
        self.cfg = cfg
        self.cost = build(COSTS, cfg.cost)

    @torch.no_grad()
    def plan(self, model, belief: Belief, goal: Goal, prev_plan: Optional[Tensor] = None,
             generator: Optional[torch.Generator] = None) -> Tensor:
        c = self.cfg
        dev = belief.k.device
        if belief.batch_size != 1:
            raise ValueError("CEM plans for one belief at a time")
        shape = (c.horizon, model.action_chunk, model.action_dim)

        # Common random numbers: one set of worlds and per-step noise, shared by every candidate.
        start = model.resample(belief.repeat(c.worlds), model.draw_noise(c.worlds, generator))
        step_noise = [model.draw_noise(c.worlds, generator) for _ in range(c.horizon)]
        self.cost.reset(goal, generator)

        mean = torch.zeros(shape, device=dev)
        if prev_plan is not None:                     # warm start, shifted by one chunk
            mean[:-1] = prev_plan[1:]
        std = torch.full(shape, c.init_std, device=dev)

        for _ in range(c.iters):
            eps = torch.randn((c.candidates, *shape), generator=generator, device="cpu").to(dev)
            acts = (mean + std * eps).clamp(c.action_low, c.action_high)
            costs = self.score(model, start, step_noise, acts, goal)
            elite = acts[costs.topk(c.elites, largest=False).indices]
            mean, std = elite.mean(0), elite.std(0).clamp_min(c.min_std)
        return mean

    def score(self, model, start: Belief, step_noise, acts: Tensor, goal: Goal) -> Tensor:
        """acts (C, H, chunk, d_a) -> cost per candidate (C,), combined over the shared worlds."""
        n_c, w = acts.shape[0], start.batch_size
        b = start.repeat(n_c)                                  # index = candidate * W + world
        for h in range(acts.shape[1]):
            noise = step_noise[h].repeat(n_c) if step_noise[h] is not None else None
            b = model.predict(b, acts[:, h].repeat_interleave(w, dim=0), noise)
        cost = self.cost(model, b, goal).view(n_c, w)
        return cost.mean(1) + (self.cfg.beta * cost.std(1) if self.cfg.beta else 0.0)
