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

Where this sits in DINO-WM
--------------------------
``DinoWM.encode`` (model.py) calls these two embeddings once per frame and
copies each result onto all 196 patch tokens of that frame, so every token
of the predictor's input is ``[visual 384 | proprio 10 | action 10]``.

For K-WM: K-WM has no equivalent of this file yet. In K-WM the action enters
the prediction model P (kwm/models/kwm/predictor.py, see
docs/subsystems/prediction_model.md) rather than being glued onto patch
tokens, and in the method overview proprioception shows up as a *readout
target* (L_prop, a content-query head in kwm/modules/heads.py), not as a
token glued onto every patch. A small per-step linear
embedding like this one is still a reasonable way for P to turn the 10-dim
action chunk into a d-dim vector.
"""

from __future__ import annotations

import torch
from torch import nn


class ProprioceptiveEmbedding(nn.Module):
    """A per-time-step linear map from ``in_chans`` numbers to ``emb_dim`` numbers.

    Written as a 1-D convolution over time (as in DINO-WM, which borrowed the
    "tubelet" idea from video ViTs). With the default ``tubelet_size = 1`` the
    kernel covers a single time step and the stride is 1, so the conv is
    exactly ``x @ W.T + b`` applied to every step on its own (checked in
    tests/test_dino_wm.py::test_embedding_is_per_step_linear).

    Args:
        in_chans: numbers per time step in the input (10 for a Push-T action
            chunk, 4 for Push-T proprio).
        emb_dim: numbers per time step in the output (10 for both on Push-T).
        tubelet_size: how many consecutive time steps one output mixes. Always
            1 in DINO-WM; a larger value would also shrink t by that factor.

    Shapes:
        input  (b, t, in_chans)
        output (b, t, emb_dim)
    """

    def __init__(self, in_chans: int, emb_dim: int, tubelet_size: int = 1):
        """Build the embedding: one Conv1d with ``emb_dim`` filters, each ``tubelet_size`` steps long.

        Args:
            in_chans: input numbers per step (10 for actions, 4 for proprio).
            emb_dim: output numbers per step (10 on Push-T).
            tubelet_size: steps per kernel; 1 makes this a per-step linear layer.
        """
        super().__init__()                # nn.Module setup: must run before any submodule is assigned
        self.in_chans = in_chans          # kept only for reference / printing
        self.emb_dim = emb_dim            # read by nobody else, but handy when debugging shapes
        self.tubelet_size = tubelet_size  # 1 in every DINO-WM config
        # Conv1d weight is (out_channels, in_channels, kernel) = (emb_dim, in_chans, 1).
        # The attribute is called ``patch_embed`` because that is the name in the
        # released checkpoint's state dict; renaming it would break loading.
        self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=tubelet_size, stride=tubelet_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed every time step.

        Args:
            x: (b, t, in_chans) normalized actions or proprio.

        Returns:
            (b, t, emb_dim). With tubelet_size 1, output step i depends only on input step i.
        """
        # Conv1d wants channels before time: (b, t, c) -> (b, c, t).
        # It slides along the last axis (time), then we swap back to (b, t, emb_dim).
        return self.patch_embed(x.transpose(1, 2)).transpose(1, 2)
