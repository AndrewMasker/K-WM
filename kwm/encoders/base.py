"""Frozen observation encoders, chosen by name. They run offline to build the token cache."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kwm.registry import ENCODERS


class Encoder(nn.Module):
    """frames (B, 3, H, W) in [0, 1] -> tokens (B, N_m, d_m). Always frozen."""

    modality: str = "image"
    n_tokens: int
    dim: int


@dataclass
class DinoV2Config:
    name: str = "dinov2_vits14"
    hub_repo: str = "facebookresearch/dinov2"
    image_size: int = 224


@ENCODERS.register("dinov2_vits14", DinoV2Config)
class DinoV2(Encoder):
    """DINOv2 ViT-S/14: 256 patch tokens of 384 dims at 224x224, as DINO-WM uses on Push-T."""

    n_tokens, dim = 256, 384

    def __init__(self, cfg: DinoV2Config):
        super().__init__()
        self.cfg = cfg
        self.net = None   # loaded lazily so importing the registry needs no download

    def _load(self) -> None:
        self.net = torch.hub.load(self.cfg.hub_repo, "dinov2_vits14").eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, frames: Tensor) -> Tensor:
        if self.net is None:
            self._load()
        mean = frames.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = frames.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        x = nn.functional.interpolate(frames, size=self.cfg.image_size, mode="bilinear", align_corners=False)
        return self.net.forward_features((x - mean) / std)["x_norm_patchtokens"]


@dataclass
class VJEPA2Config:
    name: str = "vjepa2_vitg"
    image_size: int = 256


@ENCODERS.register("vjepa2_vitg", VJEPA2Config)
class VJEPA2(Encoder):
    """STUB: V-JEPA 2 ViT-g, 256 x 1408 per frame. How to feed single frames is still open."""

    n_tokens, dim = 256, 1408

    def __init__(self, cfg: VJEPA2Config):
        super().__init__()
        raise NotImplementedError("V-JEPA 2 encoder is not wired up yet")
