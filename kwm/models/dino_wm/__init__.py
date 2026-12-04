"""The DINO-WM baseline, ported from gaoyuezhou/dino_wm (MIT licence, see LICENSE_DINO_WM).

- config.py     DinoWMConfig (framework schema + DINO-WM settings) and CEMConfig
                (DINO-WM's paper-parity planner)
- model.py      DinoWM (parity internals, framework training contract, and
                K-WM belief-planning adapter), released-checkpoint loader, and
                build(), the one symbol kwm/registry.py needs for model=dino_wm
- predictor.py  DINO-WM's frame-causal ViT predictor (paper/checkpoint parity)
- embeddings.py DINO-WM's Conv1d action/proprio embeddings (checkpoint parity)
- encoder.py    frozen DINOv2 ViT-S/14 with DINO-WM's 196 px resize (paper parity)
- planning.py   DINO-WM's own CEM, cost and MPC loop (paper parity; uses
                rollout/encode_obs, not the belief-planning adapter)

Suggested reading order, from the bottom up: encoder.py (pixels to patch
tokens), embeddings.py (actions and proprio to small vectors), predictor.py
(the transformer that predicts the next frame), model.py (how the pieces form
a state, the framework contract, and the belief-planning adapter), then
planning.py (how DINO-WM itself plans).
"""

from .model import DinoWM, DinoWMBelief, DinoWMConfig, DinoWMGoal, build, load_released_checkpoint
from .planning import CEMConfig, objective_last, plan_cem, plan_mpc

__all__ = [
    "DinoWM",
    "DinoWMBelief",
    "DinoWMConfig",
    "DinoWMGoal",
    "load_released_checkpoint",
    "CEMConfig",
    "objective_last",
    "plan_cem",
    "plan_mpc",
    "build",
]
