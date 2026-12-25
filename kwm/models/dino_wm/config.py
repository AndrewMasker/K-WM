"""DINO-WM's settings: the one place each setting and its default is written.

Two dataclasses, one per config group:

- ``DinoWMConfig``: the ``model`` group when ``model=dino_wm`` (configs/model/dino_wm.yaml).
- ``CEMConfig``: the ``planner`` group when ``planner=dino_wm_cem`` (configs/planner/dino_wm_cem.yaml).

How a setting reaches the model::

    DinoWMConfig (this file)           every key, its type and its default
      + configs/model/dino_wm.yaml     only links to the data config, e.g. frameskip: ${data.action_chunk}
      + command line                   e.g. model.depth=4
      -> Hydra checks the result against DinoWMConfig: an unknown key or a wrong type fails at startup
      -> DinoWM.from_config(...)       builds DinoWMConfig from it and then the model

``kwm/config/schema.py`` registers both dataclasses with Hydra (as
``model/dino_wm_schema`` and ``planner/dino_wm_cem_schema``), and each YAML
lists its schema first in its ``defaults``. To add a setting, add a field
here; nothing else has to change for it to be settable from the command line.

Kept free of torch so the config schemas can load without the model code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DinoWMConfig:
    """Every DINO-WM model setting, with DINO-WM's Push-T values as defaults.

    Sources: conf/train.yaml (history, frameskip, embedding sizes, LRs),
    conf/predictor/vit.yaml (depth, heads, mlp_dim, dropout), train.py:243-265
    (n_patches, predictor width) and datasets/pusht_dset.py (proprio_dim).
    """

    # Framework / build plumbing (registry, eval, and DINO-WM's released checkpoint)
    name: str = "dino_wm"               # framework: package kwm/registry.py imports (kwm/models/dino_wm/)
    checkpoint: Optional[str] = None    # DINO-WM parity only: released model_latest.pth, or None for random weights
    load_encoder: bool = True           # False: no DINOv2, so only cached tokens are accepted

    # Observations and actions. configs/model/dino_wm.yaml links these to the data config.
    # Suites also read frameskip; planning.py reads action_dim, frameskip and model_action_dim.
    n_patches: int = 196                # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384               # DINOv2 ViT-S/14 width
    action_dim: int = 2                 # one env action (pusher delta)
    frameskip: int = 5                  # env actions per model step (also read by plan/viz suites)
    proprio_dim: int = 4                # agent position and velocity
    img_size: int = 224                 # frames arrive at this size; DINOv2 then sees 196 px
    encoder: str = "dinov2_vits14"      # torch.hub name of the frozen encoder

    # DINO-WM paper architecture: embeddings and frame-causal ViT predictor (~19M parameters)
    action_emb_dim: int = 10
    proprio_emb_dim: int = 10
    history: int = 3                    # num_hist: frames the predictor reads
    depth: int = 6
    heads: int = 16
    dim_head: int = 64                  # vit.py default, not dim // heads
    mlp_dim: int = 2048
    dropout: float = 0.1
    emb_dropout: float = 0.0

    # DINO-WM paper optimizers (conf/train.yaml training.*): AdamW for the predictor, and one
    # for the action and proprio encoders together. Batch size and epochs are
    # train settings (configs/experiment/dino_wm_pusht.yaml).
    predictor_lr: float = 5e-4
    action_encoder_lr: float = 5e-4

    @property
    def model_action_dim(self) -> int:
        """Width of one model-step action: frameskip actions concatenated (10)."""
        return self.action_dim * self.frameskip

    @property
    def token_dim(self) -> int:
        """DINO-WM parity: width of one predictor token (visual + proprio emb + action emb = 404)."""
        return self.visual_dim + self.proprio_emb_dim + self.action_emb_dim


@dataclass
class CEMConfig:
    """DINO-WM paper-parity CEM planner: conf/plan_pusht.yaml, planner.sub_planner and objective."""

    name: str = "dino_wm_cem"           # the planner group's name; the suites check it
    horizon: int = 5                    # model steps per plan (5 x 5 = 25 env steps)
    topk: int = 30                      # elites kept to refit the Gaussian
    num_samples: int = 300              # candidate sequences per iteration
    var_scale: float = 1.0              # starting std, in normalized action units
    opt_steps: int = 30                 # CEM iterations
    alpha: float = 1.0                  # proprio weight in the cost

    def __post_init__(self) -> None:
        """Reject invalid CEM counts early (e.g. topk=1 makes unbiased std return NaN)."""
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.opt_steps < 1:
            raise ValueError(f"opt_steps must be >= 1, got {self.opt_steps}")
        if self.topk < 2:
            raise ValueError(f"topk must be >= 2 (unbiased std needs at least 2 elites), got {self.topk}")
        if self.num_samples < self.topk:
            raise ValueError(f"num_samples ({self.num_samples}) must be >= topk ({self.topk})")
        if self.var_scale <= 0:
            raise ValueError(f"var_scale must be > 0, got {self.var_scale}")
        if self.alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}")
