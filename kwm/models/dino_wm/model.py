"""DINO-WM baseline behind the same interface (docs/experiments/dino_wm_comparison.md).

DINO-WM's state is the frozen DINOv2 patch tokens of the last ``history``
frames, and its ViT predictor maps them and an action to the next frame's
tokens. In this interface:

- ``init_belief(obs)`` puts the frame's tokens in the history,
- ``predict`` runs the predictor and shifts the history,
- ``correct`` replaces the predicted frame with the observed one (it just encodes),
- ``decode`` returns the predicted tokens, since DINO-WM plans in encoder space.

It is deterministic, so ``draw_noise`` and ``resample`` keep their defaults.
STUB: the predictor port and checkpoint loading are still to be written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from torch import Tensor, nn

from kwm.data.spec import ModalitySpec
from kwm.models.base import WorldModel
from kwm.registry import MODELS
from kwm.types import Batch, Belief, LossOutput, Obs, StepNoise

_TODO = "DINO-WM wrapper: port the ViT predictor and load the released Push-T checkpoint"


@dataclass
class DinoWMConfig:
    name: str = "dino_wm"
    checkpoint: Optional[str] = None     # path to DINO-WM's released Push-T checkpoint
    history: int = 3                     # frames of history (num_hist)
    frameskip: int = 5
    norm: Any = None                     # unused; present so the shared norm group can be set
    modalities: dict[str, ModalitySpec] = field(default_factory=lambda: {"image": ModalitySpec()})
    action_dim: int = 2
    action_chunk: int = 5
    proprio_dim: int = 2


@MODELS.register("dino_wm", DinoWMConfig)
class DinoWM(WorldModel):
    def __init__(self, cfg: DinoWMConfig):
        super().__init__()
        self.cfg = cfg
        self.primary_modality = next(iter(cfg.modalities))
        self.predictor: Optional[nn.Module] = None   # filled when the checkpoint loader exists

    def init_belief(self, obs: Obs, noise: Optional[StepNoise] = None) -> Belief:
        raise NotImplementedError(_TODO)

    def predict(self, belief: Belief, action: Tensor, noise: Optional[StepNoise] = None) -> Belief:
        raise NotImplementedError(_TODO)

    def correct(self, belief: Belief, obs: Obs, noise: Optional[StepNoise] = None) -> Belief:
        raise NotImplementedError(_TODO)

    def decode(self, belief: Belief, patch_idx: Optional[Tensor] = None,
               modality: Optional[str] = None) -> Tensor:
        raise NotImplementedError(_TODO)

    def loss(self, batch: Batch, losses) -> LossOutput:
        raise NotImplementedError("DINO-WM is evaluated from its released checkpoint, not retrained here")
