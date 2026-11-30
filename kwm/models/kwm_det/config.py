"""KWM-det's settings: the one place each setting and its default is written.

Currently, one dataclasses, with one per config group:

- ``KWMDetConfig``: the ``model`` group when ``model=kwm_det`` (configs/model/kwm_det.yaml).

How a setting reaches the model::

    KWMDetConfig (this file)           every key, its type and its default
      + configs/model/kwm_det.yaml     only links to the data config, e.g. frameskip: ${data.action_chunk}
      + command line                   e.g. model.depth=4
      -> Hydra checks the result against KWMDetConfig: an unknown key or a wrong type fails at startup
      -> KWMDet.from_config(...)       builds KWMDetConfig from it and then the model

``kwm/config/schema.py`` registers the dataclass with Hydra (as
``model/kwm_det_schema``), and each YAML
lists its schema first in its ``defaults``. To add a setting, add a field
here; nothing else has to change for it to be settable from the command line.

Kept free of torch so the config schemas can load without the model code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

@dataclass
class KWMDetConfig:
    """Every KWM-Det model setting, with DINO-WM's Push-T values as defaults.

    Sources: conf/train.yaml (history, frameskip, embedding sizes, LRs),
    conf/predictor/vit.yaml (depth, heads, mlp_dim, dropout), train.py:243-265
    (n_patches, predictor width) and datasets/pusht_dset.py (proprio_dim).
    """

    # How to build it (read by kwm/registry.py and from_config, not by the network)
    name: str = "kwm_det"               # the package kwm/registry.py imports (kwm/models/kwm_det/)
    checkpoint: Optional[str] = None    # DINO-WM's released model_latest.pth, or None for random weights
    load_encoder: bool = True           # False: no DINOv2, so only cached tokens are accepted

    # Observations and actions. configs/model/dino_wm.yaml links these to the data config.
    n_patches: int = 196                # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384               # DINOv2 ViT-S/14 width
    action_dim: int = 2                 # one env action (pusher delta)
    frameskip: int = 5                  # env actions per model step
    proprio_dim: int = 4                # agent position and velocity
    img_size: int = 224                 # frames arrive at this size; DINOv2 then sees 196 px
    encoder: str = "dinov2_vits14"      # torch.hub name of the frozen encoder

    # Embeddings and predictor (about 19M parameters at these sizes)
    action_emb_dim: int = 10
    proprio_emb_dim: int = 10
    history: int = 3                    # num_hist: frames the predictor reads
    depth: int = 6
    heads: int = 16
    dim_head: int = 64                  # vit.py default, not dim // heads
    mlp_dim: int = 2048
    dropout: float = 0.1
    emb_dropout: float = 0.0

    # Optimizers (conf/train.yaml training.*): AdamW for the predictor, and one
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
        """Width of one predictor token: visual + proprio emb + action emb = 384 + 10 + 10 = 404."""
        return self.visual_dim + self.proprio_emb_dim + self.action_emb_dim
