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

The whole path, with shapes, for one Push-T frame::

    env / video frame      (224, 224, 3) uint8, channels last, 0..255
      preprocess_frames -> (3, 224, 224) float in [-1, 1], channels first
      DinoV2Encoder        resize to (3, 196, 196)
                           DINOv2 cuts it into 14 x 14 px patches -> 14 x 14 = 196 patches
                        -> (196, 384) "x_norm_patchtokens" (LayerNorm'd patch features)

For K-WM: these patch tokens are what the method overview calls the
observation tokens **O**. They are frozen (no gradient ever reaches DINOv2),
which is what makes them a safe grounding target for the decoder D
(docs/subsystems/perception.md and decoder.md). K-WM's own frozen-encoder
wrapper is meant to live in kwm/encoders/base.py; this class is a working
example of what that wrapper has to do. Note K-WM's configs plan for 224 px
inputs (256 patches), while DINO-WM uses 196 px (196 patches).
"""

from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F
from torch import nn

DINOV2_PATCH_SIZE = 14  # DINOv2 ViT-S/14 cuts images into 14 x 14 pixel patches
DECODER_SCALE = 16      # DINO-WM's VQ-VAE upsampling factor, which fixes the patch grid


def _resize_short_side(x: torch.Tensor, size: int) -> torch.Tensor:
    """torchvision.transforms.Resize(int) on a (n, c, h, w) float tensor.

    Scales the image so its *shorter* side equals ``size`` and keeps the
    aspect ratio (the longer side is rounded down, as torchvision does).
    Square inputs simply become (size, size).

    Args:
        x: (n, c, h, w) float images.
        size: target length of the shorter side, in pixels.

    Returns:
        (n, c, new_h, new_w); ``x`` itself if it is already the right size.
    """
    h, w = x.shape[-2:]                         # current height and width
    if h <= w:
        # Height is the short side: it becomes `size`, width scales by the same factor.
        new_h, new_w = size, int(size * w / h)
    else:
        new_h, new_w = int(size * h / w), size  # width is the short side
    if (new_h, new_w) == (h, w):
        return x                                # nothing to do; also avoids a (tiny) interpolation error
    # antialias=True low-pass filters before downsampling, as torchvision's Resize
    # does on tensors. Without it, downsampled frames alias and DINOv2's features
    # (and so the checkpoint's inputs) would differ slightly.
    return F.interpolate(x, size=(new_h, new_w), mode="bilinear", antialias=True, align_corners=False)


def _center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    """torchvision.transforms.CenterCrop(size): cut the central (size, size) window out of (..., h, w)."""
    h, w = x.shape[-2:]                  # the last two dims are height and width
    # Same rounding as torchvision, so an odd leftover pixel goes to the same side.
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))  # same for the width
    return x[..., top : top + size, left : left + size]


def preprocess_frames(frames: torch.Tensor, img_size: int = 224) -> torch.Tensor:
    """DINO-WM's dataset transform: raw frames -> normalized (..., 3, img_size, img_size).

    frames: uint8 or float in [0, 255], channels-last, shape (..., H, W, 3).
    Returns float pixels in [-1, 1], channels-first. This is step 1 above; step 2
    happens inside ``DinoV2Encoder``.

    Any number of leading dims is allowed, e.g. (T, H, W, 3) for a video or
    (B, H, W, 3) for a batch of env frames; they come back unchanged in front
    of (3, img_size, img_size).
    """
    lead = frames.shape[:-3]             # whatever comes before (H, W, 3), e.g. (T,) or (B,)
    # Flatten the leading dims into one batch dim n, move channels first
    # ((n, H, W, 3) -> (n, 3, H, W)) and scale 0..255 to 0..1.
    x = frames.reshape(-1, *frames.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
    x = _resize_short_side(x, img_size)  # Push-T frames are already 224 x 224, so this is usually a no-op
    x = _center_crop(x, img_size)        # cut the central 224 x 224 (no-op for square frames)
    # Mean 0.5, std 0.5 per channel: [0, 1] -> [-1, 1]. Not ImageNet statistics (see above).
    x = (x - 0.5) / 0.5
    # Restore the leading dims: (n, 3, S, S) -> (..., 3, S, S).
    return x.reshape(*lead, 3, img_size, img_size)


class DinoV2Encoder(nn.Module):
    """Frozen DINOv2 returning normalized patch tokens ("x_norm_patchtokens").

    ``backbone`` can be passed in (tests use a tiny stand-in). By default it is
    loaded from torch.hub, which downloads the DINOv2 code from GitHub and the
    weights from dl.fbaipublicfiles.com on first use.

    The encoder is frozen: its parameters never get gradients and it always
    stays in eval mode, as in DINO-WM (``train_encoder: False``).

    Args:
        name: torch.hub model name; ``dinov2_vits14`` is ViT-S/14 with 384-dim tokens.
        img_size: the size ``preprocess_frames`` produced (224). The encoder
            itself runs at ``(img_size // 16) * 14`` = 196 px.
        backbone: an already-built backbone. It must have ``num_features``
            and ``forward_features(x) -> {"x_norm_patchtokens": ...}`` like DINOv2.

    Shapes:
        input  (n, 3, 224, 224) pixels in [-1, 1]
        output (n, n_patches, emb_dim) = (n, 196, 384) for ViT-S/14
    """

    def __init__(self, name: str = "dinov2_vits14", img_size: int = 224, backbone: nn.Module | None = None):
        """Load (or take) the backbone, work out the patch grid, and freeze every parameter.

        Args:
            name: torch.hub entry point in facebookresearch/dinov2.
            img_size: the size frames arrive at (224); the encoder's own input size is derived from it.
            backbone: skip torch.hub and use this module instead.
        """
        super().__init__()                    # nn.Module setup
        self.name = name                      # remembered for reference; not used after loading
        if backbone is None:                  # the normal path: download (first time) and build DINOv2
            with warnings.catch_warnings():   # the filter below is undone when this block ends
                # DINOv2 warns three times that the optional xFormers package is
                # missing; it then uses plain PyTorch layers, which is fine here.
                warnings.filterwarnings("ignore", message=r"xFormers is not available", category=UserWarning)
                # Downloads the repo's hubconf.py from GitHub, then the weights; both are cached
                # under ~/.cache/torch/hub so later runs work offline.
                backbone = torch.hub.load("facebookresearch/dinov2", name)
        self.backbone = backbone              # registered as a submodule, so its weights appear under "encoder.backbone.*"
        # DINOv2 models carry their patch size; fall back to 14 for backbones that do not.
        self.patch_size = getattr(backbone, "patch_size", DINOV2_PATCH_SIZE)
        self.emb_dim = backbone.num_features  # 384 for ViT-S
        # 224 // 16 * 14 = 196 pixels -> 14 x 14 patches.
        self.encoder_image_size = (img_size // DECODER_SCALE) * self.patch_size
        # Patches per side (196 // 14 = 14), squared: 196 patches per frame.
        self.n_patches = (self.encoder_image_size // self.patch_size) ** 2
        # Freeze: no parameter of DINOv2 will ever receive a gradient, so the
        # optimizers built in DinoWM.configure_optimizers never touch it.
        for p in self.backbone.parameters():  # every weight tensor inside DINOv2
            p.requires_grad_(False)           # autograd will never compute a gradient for it
        self.backbone.eval()                  # eval mode: no dropout / stochastic depth inside DINOv2

    def train(self, mode: bool = True) -> "DinoV2Encoder":
        """Ignore ``mode``: the encoder stays in eval mode even when the world model trains.

        ``DinoWM.train()`` calls ``train()`` on every submodule. Overriding it
        here keeps DINOv2 deterministic while the predictor trains with dropout.
        """
        # Frozen: ignore model.train() so DINOv2 never switches to train mode.
        return super().train(False)  # nn.Module.train(False) == .eval(), applied to every submodule

    @torch.no_grad()  # frozen: no autograd graph is built, which also saves memory
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode a flat batch of preprocessed frames into patch tokens.

        Args:
            images: (n, 3, 224, 224), pixels in [-1, 1] from ``preprocess_frames``.

        Returns:
            (n, n_patches, emb_dim) = (n, 196, 384), patch tokens in row-major
            grid order (left to right, then top to bottom). No CLS token.
        """
        # Step 2 of the pipeline: 224 -> 196 px, so DINOv2 sees a 14 x 14 grid of patches.
        x = _resize_short_side(images, self.encoder_image_size)
        # forward_features returns a dict of token sets; "x_norm_patchtokens" is
        # the patch tokens after DINOv2's final LayerNorm, without the CLS token.
        return self.backbone.forward_features(x)["x_norm_patchtokens"]
