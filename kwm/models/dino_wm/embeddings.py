"""Action and proprio embeddings for DINO-WM.

Ported from gaoyuezhou/dino_wm@0a9492f, models/proprio.py (MIT licence, see
LICENSE_DINO_WM). DINO-WM uses the same class for both the action encoder and
the proprio encoder (conf/action_encoder/proprio.yaml,
conf/proprio_encoder/proprio.yaml).

With ``tubelet_size = 1`` the Conv1d is just a linear layer applied to each
time step independently: a (b, t, in_chans) input becomes (b, t, emb_dim).
It stays a Conv1d so that the checkpoint's ``patch_embed.weight`` of shape
(emb_dim, in_chans, 1) loads unchanged.

Push-T sizes:
- action encoder: in_chans = 2 * frameskip = 10 (five 2-D pusher deltas
  concatenated), emb_dim = 10.
- proprio encoder: in_chans = 4 (agent x, y and velocity x, y), emb_dim = 10.

Both inputs are normalized by the dataset statistics before they get here
(see PUSHT_STATS in model.py).
"""

from __future__ import annotations

import torch
from torch import nn


class ProprioceptiveEmbedding(nn.Module):
    def __init__(self, in_chans: int, emb_dim: int, tubelet_size: int = 1):
        super().__init__()
        self.in_chans = in_chans
        self.emb_dim = emb_dim
        self.tubelet_size = tubelet_size
        self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=tubelet_size, stride=tubelet_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, t, in_chans) -> (b, t, emb_dim)."""
        return self.patch_embed(x.transpose(1, 2)).transpose(1, 2)
