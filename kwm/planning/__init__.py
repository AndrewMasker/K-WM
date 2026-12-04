"""Model-agnostic belief-based planning (see docs/subsystems/planning.md).

Files:
    config.py      torch-free ``BeliefCEMConfig`` dataclass (planner=belief_cem)
    belief_cem.py  ``BeliefModel`` / ``BeliefPlanningEnv`` protocols, ``plan_belief_cem``, ``plan_belief_mpc``
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import BeliefCEMConfig

if TYPE_CHECKING:
    from .belief_cem import Belief, BeliefModel, BeliefPlanningEnv, Goal, plan_belief_cem, plan_belief_mpc

_BELIEF_CEM_EXPORTS = frozenset({
    "Belief",
    "BeliefModel",
    "BeliefPlanningEnv",
    "Goal",
    "plan_belief_cem",
    "plan_belief_mpc",
})

__all__ = [
    "Belief",
    "BeliefCEMConfig",
    "BeliefModel",
    "BeliefPlanningEnv",
    "Goal",
    "plan_belief_cem",
    "plan_belief_mpc",
]


def __getattr__(name: str):
    """Lazily import torch-dependent planning symbols so ``kwm.planning.config`` stays torch-free."""
    if name in _BELIEF_CEM_EXPORTS:
        from . import belief_cem

        return getattr(belief_cem, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
