from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModalitySpec:
    """Shape of one modality's frozen-encoder tokens."""

    n_tokens: int = 256   # DINOv2 ViT-S/14 at 224x224: 16 x 16 patches
    dim: int = 384
