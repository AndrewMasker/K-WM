"""The DINO-WM baseline, ported from gaoyuezhou/dino_wm (MIT licence, see LICENSE_DINO_WM).

- config.py     DinoWMConfig and CEMConfig: every setting and its default
- model.py      DinoWM behind the WorldModel interface, plus released-checkpoint loading
- predictor.py  the frame-causal ViT predictor
- embeddings.py the action and proprio embeddings
- encoder.py    frozen DINOv2 ViT-S/14 and DINO-WM's image preprocessing
- planning.py   DINO-WM's own CEM, cost and MPC loop

Suggested reading order, from the bottom up: encoder.py (pixels to patch
tokens), embeddings.py (actions and proprio to small vectors), predictor.py
(the transformer that predicts the next frame), model.py (how the pieces form
a state and the five WorldModel methods), then planning.py (how the model is
used to choose actions). The K-WM model in kwm/models/kwm/ is meant to expose
the same methods, so model.py is the closest thing to a worked example of
what kwm/models/kwm/model.py has to provide.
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
