"""The DINO-WM baseline, ported from gaoyuezhou/dino_wm (MIT licence, see LICENSE_DINO_WM).

- model.py      DinoWM behind the WorldModel interface, plus released-checkpoint loading
- predictor.py  the frame-causal ViT predictor
- embeddings.py the action and proprio embeddings
- encoder.py    frozen DINOv2 ViT-S/14 and DINO-WM's image preprocessing
- planning.py   DINO-WM's own CEM, cost and MPC loop
"""

from .model import PUSHT_STATS, DinoWM, DinoWMBelief, DinoWMConfig, load_released_checkpoint
from .planning import CEMConfig, objective_last, plan_cem, plan_mpc

__all__ = [
    "PUSHT_STATS",
    "DinoWM",
    "DinoWMBelief",
    "DinoWMConfig",
    "load_released_checkpoint",
    "CEMConfig",
    "objective_last",
    "plan_cem",
    "plan_mpc",
]
