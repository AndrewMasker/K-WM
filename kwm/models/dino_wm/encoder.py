"""The frozen DINOv2 ViT-S/14 patch encoder, with DINO-WM's exact image pipeline.

DINO-WM paper and checkpoint parity: follows gaoyuezhou/dino_wm@0a9492f,
models/dino.py (the encoder), datasets/img_transforms.py (the dataset
transform) and models/visual_world_model.py:57-63 (the extra resize before the
encoder). MIT licence, see LICENSE_DINO_WM. Nothing in this file is part of
the framework contract; another model can reuse ``DinoV2Encoder`` for the same
196-patch cache or supply its own encoder.

The image pipeline has a detail that is easy to miss
---------------------------------------------------
1. The dataset transform (``preprocess_frames`` in kwm/data/pusht.py) resizes frames to 224, centre-crops 224 x 224 and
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

The whole path, with shapes, for one Push-T frame::

    env / video frame      (224, 224, 3) uint8, channels last, 0..255
      preprocess_frames -> (3, 224, 224) float in [-1, 1], channels first
      DinoV2Encoder        resize to (3, 196, 196)
                           DINOv2 cuts it into 14 x 14 px patches -> 14 x 14 = 196 patches
                        -> (196, 384) "x_norm_patchtokens" (LayerNorm'd patch features)
"""

from __future__ import annotations

import warnings

import torch
from torch import nn

from kwm.data.pusht import resize_short_side

DINOV2_PATCH_SIZE = 14  # DINOv2 ViT-S/14 cuts images into 14 x 14 pixel patches
DECODER_SCALE = 16      # DINO-WM's VQ-VAE upsampling factor, which fixes the patch grid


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
        x = resize_short_side(images, self.encoder_image_size)
        # forward_features returns a dict of token sets; "x_norm_patchtokens" is
        # the patch tokens after DINOv2's final LayerNorm, without the CLS token.
        return self.backbone.forward_features(x)["x_norm_patchtokens"]
