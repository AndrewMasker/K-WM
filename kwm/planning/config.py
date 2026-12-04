"""Belief-based CEM planner settings: the one place each setting and default is written.

``BeliefCEMConfig`` is the ``planner`` group when ``planner=belief_cem``
(configs/planner/belief_cem.yaml), registered in ``kwm/config/schema.py`` as
``planner/belief_cem_schema``. Defaults match DINO-WM's Push-T search budget
(``CEMConfig`` in kwm/models/dino_wm/config.py) so K-WM variants and DINO-WM
are compared under identical search settings (see docs/subsystems/planning.md
and docs/experiments/dino_wm_comparison.md).

Kept free of torch so Hydra schemas load without importing PyTorch or model code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BeliefCEMConfig:
    """Shared belief-based CEM planner settings (kwm/planning/belief_cem.py)."""

    name: str = "belief_cem"            # the planner group's name; suites dispatch on it
    horizon: int = 5                    # model steps per plan (5 x 5 = 25 env steps)
    topk: int = 30                      # elites kept to refit the Gaussian
    num_samples: int = 300              # candidate sequences per iteration
    var_scale: float = 1.0              # starting std, in normalized action units
    opt_steps: int = 30                 # CEM iterations
    alpha: float = 1.0                  # proprio weight in model.goal_cost (0.0 disables proprio cost)

    def __post_init__(self) -> None:
        """Reject invalid CEM counts and weights at startup (e.g. topk=1 makes unbiased std NaN)."""
        if self.horizon < 1:                                          # a plan must span at least one model step
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.opt_steps < 1:                                        # at least one CEM iteration must run
            raise ValueError(f"opt_steps must be >= 1, got {self.opt_steps}")
        if self.topk < 2:                                             # unbiased std needs at least 2 elites
            raise ValueError(f"topk must be >= 2 (unbiased std needs at least 2 elites), got {self.topk}")
        if self.num_samples < self.topk:                              # cannot select more elites than candidates
            raise ValueError(f"num_samples ({self.num_samples}) must be >= topk ({self.topk})")
        if self.var_scale <= 0:                                       # initial sampling std must be strictly positive
            raise ValueError(f"var_scale must be > 0, got {self.var_scale}")
        if self.alpha < 0:                                            # proprio cost weight must be non-negative
            raise ValueError(f"alpha must be >= 0, got {self.alpha}")
