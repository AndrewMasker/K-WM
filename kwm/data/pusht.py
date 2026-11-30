"""Push-T data constants and DINO-WM's image pipeline, shared by the dataset, the token cache, the suites and the model.

Both come from gaoyuezhou/dino_wm@0a9492f (MIT licence, see
kwm/models/dino_wm/LICENSE_DINO_WM): the normalization statistics from
datasets/pusht_dset.py and the image transform from datasets/img_transforms.py.
They describe the data, not a model, which is why they live here rather than
in kwm/models/.

The image pipeline has two steps. ``preprocess_frames`` below is step 1, the
dataset transform: resize to 224, centre-crop 224 x 224, and normalize with
mean 0.5 and std 0.5, so pixels lie in [-1, 1] (not DINOv2's ImageNet
statistics; the released checkpoint was trained this way). Step 2, resizing
to 196 px so DINOv2 sees a 14 x 14 patch grid, happens inside
``DinoV2Encoder`` (kwm/models/dino_wm/encoder.py).

Resizing uses ``F.interpolate(mode="bilinear", antialias=True)``, which is what
torchvision's ``Resize`` does on tensors, so there is no torchvision dependency.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# datasets/pusht_dset.py:13-18. State is [agent x, agent y, T x, T y, T angle,
# agent vx, agent vy]; proprio is [agent x, agent y, agent vx, agent vy].
# Actions here are in dataset units (env units / 100).
#
# How they are used (kwm/data/datasets.py and kwm/suites/common.py):
#   normalized action  = (rel_action_pixels / action_scale - action_mean) / action_std
#   normalized proprio = (proprio - proprio_mean) / proprio_std
# "state_*" is listed for completeness; the raw state is never normalized
# because it only feeds the success test.
PUSHT_STATS = {
    "action_mean": torch.tensor([-0.0087, 0.0068]),
    "action_std": torch.tensor([0.2019, 0.2002]),
    "state_mean": torch.tensor([236.6155, 264.5674, 255.1307, 266.3721, 1.9584, -2.93032027, 2.54307914]),
    "state_std": torch.tensor([101.1202, 87.0112, 52.7054, 57.4971, 1.7556, 74.84556075, 74.14009094]),
    "proprio_mean": torch.tensor([236.6155, 264.5674, -2.93032027, 2.54307914]),
    "proprio_std": torch.tensor([101.1202, 87.0112, 74.84556075, 74.14009094]),
    "action_scale": 100.0,
}


def resize_short_side(x: torch.Tensor, size: int) -> torch.Tensor:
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


def center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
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
    x = resize_short_side(x, img_size)  # Push-T frames are already 224 x 224, so this is usually a no-op
    x = center_crop(x, img_size)        # cut the central 224 x 224 (no-op for square frames)
    # Mean 0.5, std 0.5 per channel: [0, 1] -> [-1, 1]. Not ImageNet statistics (see above).
    x = (x - 0.5) / 0.5
    # Restore the leading dims: (n, 3, S, S) -> (..., 3, S, S).
    return x.reshape(*lead, 3, img_size, img_size)
