"""The frozen DINOv2 ViT-S/14 patch encoder, with DINO-WM's exact image pipeline.

Follows gaoyuezhou/dino_wm@0a9492f: models/dino.py (the encoder),
datasets/img_transforms.py (the dataset transform) and
models/visual_world_model.py:57-63 (the extra resize before the encoder).
MIT licence, see LICENSE_DINO_WM.

The image pipeline has a detail that is easy to miss
---------------------------------------------------
1. The dataset transform resizes frames to 224, centre-crops 224 x 224 and
   normalizes with mean 0.5 and std 0.5, so pixels lie in [-1, 1]. This is
   *not* DINOv2's ImageNet normalization; DINO-WM simply uses 0.5/0.5, and the
   released checkpoint was trained on features of images normalized that way.
2. Inside the world model, frames are resized again, to
   ``(img_size // 16) * 14 = 196`` pixels, before DINOv2 sees them. The 16
   comes from the VQ-VAE decoder's upsampling factor: DINO-WM wants a 14 x 14
   patch grid so the decoder can upsample it 16x back to 224.

So DINO-WM's Push-T state is **196 patches (14 x 14) of 384 dims per frame**,
not 256 (16 x 16). The paper's A.9 says 196 x 196 for this reason while
conf/train.yaml says ``img_size: 224``; both are right. Cached tokens for the
released checkpoint must be made with this pipeline, since the predictor's
positional embedding has exactly 3 * 196 positions.

Resizing uses ``F.interpolate(mode="bilinear", antialias=True)``, which is what
torchvision's ``Resize`` does on tensors, so we do not depend on torchvision.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F
from torch import nn

DINOV2_PATCH_SIZE = 14
DECODER_SCALE = 16  # DINO-WM's VQ-VAE upsampling factor, which fixes the patch grid


def _resize_short_side(x: torch.Tensor, size: int) -> torch.Tensor:
    """torchvision.transforms.Resize(int) on a (n, c, h, w) float tensor."""
    h, w = x.shape[-2:]
    if h <= w:
        new_h, new_w = size, int(size * w / h)
    else:
        new_h, new_w = int(size * h / w), size
    if (new_h, new_w) == (h, w):
        return x
    return F.interpolate(x, size=(new_h, new_w), mode="bilinear", antialias=True, align_corners=False)


def _center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))
    return x[..., top : top + size, left : left + size]


def preprocess_frames(frames: torch.Tensor, img_size: int = 224) -> torch.Tensor:
    """DINO-WM's dataset transform: raw frames -> normalized (..., 3, img_size, img_size).

    frames: uint8 or float in [0, 255], channels-last, shape (..., H, W, 3).
    Returns float pixels in [-1, 1], channels-first. This is step 1 above; step 2
    happens inside ``DinoV2Encoder``.
    """
    lead = frames.shape[:-3]
    x = frames.reshape(-1, *frames.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
    x = _resize_short_side(x, img_size)
    x = _center_crop(x, img_size)
    x = (x - 0.5) / 0.5
    return x.reshape(*lead, 3, img_size, img_size)


class DinoV2Encoder(nn.Module):
    """Frozen DINOv2 returning normalized patch tokens ("x_norm_patchtokens").

    ``backbone`` can be passed in (tests use a tiny stand-in). By default it is
    loaded from torch.hub, which downloads the DINOv2 code from GitHub and the
    weights from dl.fbaipublicfiles.com on first use.

    The encoder is frozen: its parameters never get gradients and it always
    stays in eval mode, as in DINO-WM (``train_encoder: False``).
    """

    def __init__(self, name: str = "dinov2_vits14", img_size: int = 224, backbone: nn.Module | None = None):
        super().__init__()
        self.name = name
        if backbone is None:
            with warnings.catch_warnings():
                # DINOv2 warns three times that the optional xFormers package is
                # missing; it then uses plain PyTorch layers, which is fine here.
                warnings.filterwarnings("ignore", message=r"xFormers is not available", category=UserWarning)
                backbone = torch.hub.load("facebookresearch/dinov2", name)
        self.backbone = backbone
        self.patch_size = getattr(backbone, "patch_size", DINOV2_PATCH_SIZE)
        self.emb_dim = backbone.num_features
        # 224 // 16 * 14 = 196 pixels -> 14 x 14 patches.
        self.encoder_image_size = (img_size // DECODER_SCALE) * self.patch_size
        self.n_patches = (self.encoder_image_size // self.patch_size) ** 2
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> "DinoV2Encoder":
        # Frozen: ignore model.train() so DINOv2 never switches to train mode.
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (n, 3, 224, 224) in [-1, 1] -> (n, n_patches, emb_dim)."""
        x = _resize_short_side(images, self.encoder_image_size)
        return self.backbone.forward_features(x)["x_norm_patchtokens"]
