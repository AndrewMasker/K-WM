"""Planning costs: score imagined beliefs against a goal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from kwm.registry import COSTS


@dataclass
class Goal:
    tokens: Tensor                    # (1, N, p) goal frame in the model's target space
    proprio: Optional[Tensor] = None  # (1, p) goal agent state


@dataclass
class FeatureGoalCostConfig:
    name: str = "feature_goal"
    n_patches: Optional[int] = 64     # fixed subset per planning step; None uses every patch
    proprio_weight: float = 0.0       # DINO-WM parity uses all patches and 1.0


@COSTS.register("feature_goal", FeatureGoalCostConfig)
class FeatureGoalCost:
    """MSE between D(final imagined state) and the goal tokens, plus an optional proprio term."""

    def __init__(self, cfg: FeatureGoalCostConfig):
        self.cfg = cfg
        self.patch_idx: Optional[Tensor] = None

    def reset(self, goal: Goal, generator: Optional[torch.Generator] = None) -> None:
        """Fix the patch subset for one planning step, so every candidate sees the same patches."""
        n = goal.tokens.shape[1]
        m = self.cfg.n_patches
        if m is None or m >= n:
            self.patch_idx = None
        else:
            self.patch_idx = torch.randperm(n, generator=generator)[:m].to(goal.tokens.device)

    def __call__(self, model, belief, goal: Goal) -> Tensor:
        b = belief.batch_size
        idx = None if self.patch_idx is None else self.patch_idx[None].expand(b, -1)
        pred = model.decode(belief, idx)
        tgt = goal.tokens if idx is None else goal.tokens[:, self.patch_idx]
        cost = (pred - tgt).pow(2).mean(dim=(1, 2))
        if self.cfg.proprio_weight and goal.proprio is not None:
            p = model.proprio(belief)
            if p is not None:
                cost = cost + self.cfg.proprio_weight * (p - goal.proprio).pow(2).mean(-1)
        return cost
