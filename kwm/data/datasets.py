"""Datasets of training windows: Push-T trajectories, from video or from cached tokens (see docs/subsystems/training.md).

Follows gaoyuezhou/dino_wm@0a9492f, datasets/pusht_dset.py and
datasets/traj_dset.py (MIT licence, see kwm/models/dino_wm/LICENSE_DINO_WM).

The pusht_noise dataset on disk
-------------------------------
DINO-WM's download (https://osf.io/bmw48, ``pusht_noise.zip``) is already split
into two folders, ``train/`` and ``val/``. (Their config's ``split_ratio: 0.9``
is never used by the Push-T loader.) Each folder holds::

    states.pth          (N, T_max, 5) float: agent x, y, T x, y, T angle, zero-padded past each episode's end
    velocities.pth      (N, T_max, 2) float: agent vx, vy
    rel_actions.pth     (N, T_max, 2) float: pusher offset per env step, in pixels
    seq_lengths.pkl     list of N ints: each episode's real length
    obses/episode_000.mp4 ...  one video per episode, one frame per env step
    shapes.pkl          optional; all "T" when missing

What a training window is
-------------------------
DINO-WM trains on windows of ``num_frames = history + 1 = 4`` frames taken
every ``frameskip = 5`` env steps, so a window spans 20 env steps. The 5 env
actions between two kept frames are concatenated into one 10-dim model action.
Every start offset is used, so windows overlap heavily.

Two ways to get the visual input
--------------------------------
- From video (``cache_dir=None``): decode the episode, then apply DINO-WM's
  image transform. Returns images (4, 3, 224, 224); the model runs the frozen
  encoder. This is what DINO-WM itself does.
- From cache (``cache_dir`` set): read DINOv2 tokens written by
  ``kwm.data.cache``. Returns tokens (4, 196, 384); the model skips the encoder.

How a window is cut, for one episode (frameskip 5, num_frames 4)::

    env step:   0 1 2 3 4 | 5 6 7 8 9 | 10 ... 14 | 15 ... 19
    frames:     ^            ^            ^            ^           frames 0, 5, 10, 15 (start = 0)
    actions:    a0..a4       a5..a9       a10..a14     a15..a19    each group of 5 -> one 10-dim action
    The next window starts at env step 1, the one after at 2, and so on.

The action attached to a frame is the 5 env actions that follow it, so
``action[i]`` is what moves frame i to frame i + 1. The last frame's action
is carried along but never used by the loss (it would lead past the window).

For K-WM: K-WM trains on longer windows ("a window of a few dozen steps",
``train.window`` in kwm/config/schema.py) and from cached tokens rather than
images. ``PushTWindows`` already takes any ``num_frames``, and the model's
``train_window()`` is what sets it, so K-WM can reuse this loader. K-WM's
own token cache is planned at 224 px (256 patches), see
configs/data/pusht_dinov2.yaml, so it would be a second cache next to
DINO-WM's 196-patch one.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from kwm.models.dino_wm.encoder import preprocess_frames
from kwm.models.dino_wm.model import PUSHT_STATS


def read_video(path: str | Path) -> np.ndarray:
    """Decode every frame of an mp4 to (T, H, W, 3) uint8 RGB with PyAV."""
    import av                              # imported here so that importing this module does not need PyAV

    with av.open(str(path)) as container:  # closes the file when done
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


class PushTTrajectories:
    """One split of pusht_noise: states, actions and proprio, normalized as DINO-WM does.

    actions: (N, T_max, 2) = (rel_actions / 100 - mean) / std
    proprio: (N, T_max, 4) = ([agent x, y, vx, vy] - mean) / std
    states:  (N, T_max, 7) raw, for the success test (not normalized)

    N is the number of episodes, T_max the longest episode's length. Shorter
    episodes are zero-padded past ``seq_lengths[i]``; ``PushTWindows`` never
    cuts a window from the padding.

    Args:
        split_dir: e.g. data/pusht_noise/train.
        with_velocity: add the agent velocity to states (5 -> 7) and proprio (2 -> 4).
        cache_dir: if set, ``visual`` reads cached tokens from here instead of decoding video.
        n_episodes: keep only the first N episodes (smoke tests and small caches).
    """

    def __init__(self, split_dir: str | Path, with_velocity: bool = True, cache_dir: str | Path | None = None,
                 n_episodes: int | None = None):
        """Load the split's tensors into memory and normalize them (videos are read lazily, per window)."""
        self.dir = Path(split_dir)                                       # e.g. data/pusht_noise/train
        self.cache_dir = Path(cache_dir) if cache_dir else None          # None = decode videos
        # Small helper: read one .pth tensor file of the split as float32.
        load = lambda name: torch.load(self.dir / name, weights_only=False).float()  # noqa: E731
        states = load("states.pth")                                      # (N, T_max, 5)
        actions = load("rel_actions.pth") / PUSHT_STATS["action_scale"]  # scaled back up by the env
        with open(self.dir / "seq_lengths.pkl", "rb") as f:              # a pickled list of N ints
            self.seq_lengths = [int(x) for x in pickle.load(f)]          # plain ints, whatever type was pickled
        shapes = self.dir / "shapes.pkl"                                 # which object each episode pushes
        # All "T" for pusht_noise
        self.shapes = pickle.load(open(shapes, "rb")) if shapes.exists() else ["T"] * len(states)

        n = n_episodes or len(states)                                    # None (or 0) means every episode
        states, actions, self.seq_lengths, self.shapes = states[:n], actions[:n], self.seq_lengths[:n], self.shapes[:n]
        proprio = states[..., :2].clone()                                # agent position
        if with_velocity:                                                # DINO-WM: with_velocity: true
            vel = load("velocities.pth")[:n]                             # (n, T_max, 2) agent vx, vy
            states = torch.cat([states, vel], dim=-1)                    # (n, T_max, 7)
            proprio = torch.cat([proprio, vel], dim=-1)                  # (n, T_max, 4)

        # z-score with DINO-WM's fixed statistics (not statistics of this
        # split), so the released checkpoint sees inputs on the scale it was
        # trained on. The statistics broadcast over (N, T_max, dim).
        s = PUSHT_STATS
        self.states = states                                             # raw, in board units: only the success test reads it
        self.actions = (actions - s["action_mean"]) / s["action_std"]    # (n, T_max, 2)
        # [: proprio.shape[-1]] picks the first 2 statistics when with_velocity is off.
        self.proprio = (proprio - s["proprio_mean"][: proprio.shape[-1]]) / s["proprio_std"][: proprio.shape[-1]]
        self.action_dim = self.actions.shape[-1]                         # 2
        self.proprio_dim = self.proprio.shape[-1]                        # 4

    def __len__(self) -> int:
        """Number of episodes."""
        return len(self.seq_lengths)

    def video_path(self, idx: int) -> Path:
        """The episode's mp4, named as in pusht_noise (3-digit index, more digits past 999)."""
        return self.dir / "obses" / f"episode_{idx:03d}.mp4"

    def cache_path(self, idx: int) -> Path:
        """Where kwm.data.cache writes this episode's tokens: <cache>/<split>/episode_00000.pt."""
        assert self.cache_dir is not None  # only meaningful when a cache folder is set
        return self.cache_dir / self.dir.name / f"episode_{idx:05d}.pt"

    def visual(self, idx: int, frames: np.ndarray) -> torch.Tensor:
        """Visual input for the given env-step indices: tokens if cached, else preprocessed images."""
        if self.cache_dir is not None:  # cached tokens
            # Cached tokens are (T, 196, 384) float16 for every env step; pick the
            # window's frames and convert to float32: -> (len(frames), 196, 384).
            return torch.load(self.cache_path(idx), weights_only=True)[frames].float()
        # Decode the whole video, keep the window's frames (len(frames), H, W, 3),
        # then DINO-WM's transform -> (len(frames), 3, 224, 224) in [-1, 1].
        # Decoding a whole episode per window is slow but simple; it is what
        # makes DataLoader workers (train.num_workers) worth having.
        video = read_video(self.video_path(idx))
        return preprocess_frames(torch.from_numpy(video[frames]))


class PushTWindows(Dataset):
    """All windows of ``num_frames`` frames, ``frameskip`` env steps apart (traj_dset.py: TrajSlicerDataset).

    Each item is the batch layout ``DinoWM.loss`` expects::

        {"obs": {"visual": (num_frames, 3, 224, 224) or (num_frames, 196, 384),
                 "proprio": (num_frames, 4)},
         "action": (num_frames, frameskip * 2),
         "state": (num_frames, 7)}

    The DataLoader stacks items into a batch, adding a leading batch axis B
    to every tensor (the dict structure is kept).
    """

    def __init__(self, trajs: PushTTrajectories, num_frames: int = 4, frameskip: int = 5):
        """List every (episode, start step) where a window of ``num_frames`` frames, ``frameskip`` apart, fits."""
        # Keep the settings for __getitem__
        self.trajs, self.num_frames, self.frameskip = trajs, num_frames, frameskip
        span = num_frames * frameskip  # env steps covered by one window (20)
        # Every (episode, start) pair whose window fits inside the episode's real length.
        # An episode of length T gives T - span + 1 windows.
        self.slices = [(i, start) for i, T in enumerate(trajs.seq_lengths) for start in range(T - span + 1)]

    def __len__(self) -> int:
        """Number of windows over all episodes."""
        return len(self.slices)

    def __getitem__(self, k: int) -> dict[str, Any]:
        """Window number k, in the layout shown in the class docstring (no batch axis yet)."""
        i, start = self.slices[k]                       # episode index and first env step of the window
        end = start + self.num_frames * self.frameskip  # one past the last env step (start + 20)
        frames = np.arange(start, end, self.frameskip)  # e.g. [start, start+5, start+10, start+15]
        t = self.trajs                                  # short name
        # All 20 env actions of the window, (20, 2), regrouped into 4 chunks of
        # 5 consecutive actions, each flattened: (4, 10) = [x0, y0, x1, y1, ..., x4, y4].
        act = t.actions[i, start:end].reshape(self.num_frames, self.frameskip * t.action_dim)
        return {
            # Only the kept frames: (4, ...) and (4, 4)
            "obs": {"visual": t.visual(i, frames), "proprio": t.proprio[i, frames]},
            "action": act,                              # (4, 10)
            "state": t.states[i, frames],               # (4, 7) raw, unused by the loss
        }


def build_datasets(data_cfg: dict, num_frames: int, frameskip: int) -> dict[str, PushTWindows]:
    """{"train": ..., "val": ...} windows from a data config (configs/data/pusht_dinowm.yaml).

    ``num_frames`` and ``frameskip`` come from the model's ``train_window()``
    (see kwm/train.py), so the model, not the data config, decides how long a
    window is. Only ``name: pusht`` exists so far; a new dataset would add a
    branch (or a registry) here.
    """
    if data_cfg["name"] != "pusht":  # only Push-T has a loader so far
        raise ValueError(f"no loader for data {data_cfg['name']!r}")
    out = {}                         # split name -> PushTWindows
    for split in ("train", "val"):   # pusht_noise is already split on disk
        # Cache folder only when data.use_cache is true
        trajs = PushTTrajectories(Path(data_cfg["root"]) / split, cache_dir=data_cfg.get("cache") if data_cfg.get("use_cache") else None,
                                  n_episodes=data_cfg.get("n_episodes"))
        # Cut into windows the model asked for
        out[split] = PushTWindows(trajs, num_frames=num_frames, frameskip=frameskip)
    return out
