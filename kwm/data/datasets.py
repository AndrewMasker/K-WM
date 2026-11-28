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
    import av

    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


class PushTTrajectories:
    """One split of pusht_noise: states, actions and proprio, normalized as DINO-WM does.

    actions: (N, T_max, 2) = (rel_actions / 100 - mean) / std
    proprio: (N, T_max, 4) = ([agent x, y, vx, vy] - mean) / std
    states:  (N, T_max, 7) raw, for the success test (not normalized)
    """

    def __init__(self, split_dir: str | Path, with_velocity: bool = True, cache_dir: str | Path | None = None,
                 n_episodes: int | None = None):
        self.dir = Path(split_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        load = lambda name: torch.load(self.dir / name, weights_only=False).float()  # noqa: E731
        states = load("states.pth")
        actions = load("rel_actions.pth") / PUSHT_STATS["action_scale"]  # scaled back up by the env
        with open(self.dir / "seq_lengths.pkl", "rb") as f:
            self.seq_lengths = [int(x) for x in pickle.load(f)]
        shapes = self.dir / "shapes.pkl"
        self.shapes = pickle.load(open(shapes, "rb")) if shapes.exists() else ["T"] * len(states)

        n = n_episodes or len(states)
        states, actions, self.seq_lengths, self.shapes = states[:n], actions[:n], self.seq_lengths[:n], self.shapes[:n]
        proprio = states[..., :2].clone()  # agent position
        if with_velocity:
            vel = load("velocities.pth")[:n]
            states = torch.cat([states, vel], dim=-1)
            proprio = torch.cat([proprio, vel], dim=-1)

        s = PUSHT_STATS
        self.states = states
        self.actions = (actions - s["action_mean"]) / s["action_std"]
        self.proprio = (proprio - s["proprio_mean"][: proprio.shape[-1]]) / s["proprio_std"][: proprio.shape[-1]]
        self.action_dim = self.actions.shape[-1]
        self.proprio_dim = self.proprio.shape[-1]

    def __len__(self) -> int:
        return len(self.seq_lengths)

    def video_path(self, idx: int) -> Path:
        return self.dir / "obses" / f"episode_{idx:03d}.mp4"

    def cache_path(self, idx: int) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / self.dir.name / f"episode_{idx:05d}.pt"

    def visual(self, idx: int, frames: np.ndarray) -> torch.Tensor:
        """Visual input for the given env-step indices: tokens if cached, else preprocessed images."""
        if self.cache_dir is not None:
            return torch.load(self.cache_path(idx), weights_only=True)[frames].float()
        video = read_video(self.video_path(idx))
        return preprocess_frames(torch.from_numpy(video[frames]))


class PushTWindows(Dataset):
    """All windows of ``num_frames`` frames, ``frameskip`` env steps apart (traj_dset.py: TrajSlicerDataset).

    Each item is the batch layout ``DinoWM.loss`` expects::

        {"obs": {"visual": (num_frames, 3, 224, 224) or (num_frames, 196, 384),
                 "proprio": (num_frames, 4)},
         "action": (num_frames, frameskip * 2),
         "state": (num_frames, 7)}
    """

    def __init__(self, trajs: PushTTrajectories, num_frames: int = 4, frameskip: int = 5):
        self.trajs, self.num_frames, self.frameskip = trajs, num_frames, frameskip
        span = num_frames * frameskip
        self.slices = [(i, start) for i, T in enumerate(trajs.seq_lengths) for start in range(T - span + 1)]

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, k: int) -> dict[str, Any]:
        i, start = self.slices[k]
        end = start + self.num_frames * self.frameskip
        frames = np.arange(start, end, self.frameskip)
        t = self.trajs
        act = t.actions[i, start:end].reshape(self.num_frames, self.frameskip * t.action_dim)
        return {
            "obs": {"visual": t.visual(i, frames), "proprio": t.proprio[i, frames]},
            "action": act,
            "state": t.states[i, frames],
        }


def build_datasets(data_cfg: dict, num_frames: int, frameskip: int) -> dict[str, PushTWindows]:
    """{"train": ..., "val": ...} windows from a data config (configs/data/pusht_dinowm.yaml)."""
    if data_cfg["name"] != "pusht":
        raise ValueError(f"no loader for data {data_cfg['name']!r}")
    out = {}
    for split in ("train", "val"):
        trajs = PushTTrajectories(Path(data_cfg["root"]) / split, cache_dir=data_cfg.get("cache") if data_cfg.get("use_cache") else None,
                                  n_episodes=data_cfg.get("n_episodes"))
        out[split] = PushTWindows(trajs, num_frames=num_frames, frameskip=frameskip)
    return out
