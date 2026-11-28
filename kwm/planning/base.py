from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import Tensor

from kwm.planning.costs import Goal
from kwm.types import Belief


class Planner(ABC):
    @abstractmethod
    def plan(self, model, belief: Belief, goal: Goal, prev_plan: Optional[Tensor] = None,
             generator: Optional[torch.Generator] = None) -> Tensor:
        """Action sequence (horizon, chunk, d_a) for a belief of batch size 1; execute the first chunk."""
