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
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from kwm.config.schema import PushTDataConfig
from kwm.data.pusht import PUSHT_STATS, preprocess_frames


def read_video(path: str | Path, frames: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
    """Decode an mp4 to uint8 RGB with PyAV; if ``frames`` is given, stop after the last needed frame.

    When ``frames`` is None, returns every frame as ``(T, H, W, 3)``. When
    ``frames`` is given, only those frame indices are converted to RGB24 and
    decoding stops as soon as ``max(frames)`` has been read, avoiding wasted
    decode and colour-space conversion on the rest of the episode.
    """
    import av                                               # imported here so that importing this module does not need PyAV

    with av.open(str(path)) as container:                   # closes the file when done
        if frames is None:
            decoded = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
            if not decoded:
                raise ValueError(f"{path}: video contains no frames")
            return np.stack(decoded)
        indices = [int(i) for i in frames]
        if not indices:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)
        want = set(indices)                                 # O(1) membership test per decoded frame
        last = max(want)                                    # stop decoding right after this frame
        picked: dict[int, np.ndarray] = {}
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in want:                                 # only convert requested frames from YUV to RGB24
                picked[idx] = frame.to_ndarray(format="rgb24")
            if idx >= last:
                break
        if len(picked) != len(want):
            missing = sorted(want - set(picked))
            raise IndexError(f"{path}: requested frame(s) {missing} past end of video")
        return np.stack([picked[i] for i in indices])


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
        cache_dir: if set, ``visual`` reads cached tokens from here instead of
            decoding video, and ``check_cache`` runs at construction so a
            missing or incomplete cache fails before training starts.
        n_episodes: keep only the first N episodes (smoke tests and small caches).
    """

    def __init__(self, split_dir: str | Path, with_velocity: bool = True, cache_dir: str | Path | None = None,
                 n_episodes: int | None = None):
        """Load the split's tensors into memory and normalize them (videos are read lazily, per window)."""
        self.dir = Path(split_dir)                                       # e.g. data/pusht_noise/train
        self.cache_dir = Path(cache_dir) if cache_dir else None          # None = decode videos
        # Small helper: read one .pth tensor file of the split as float32 (plain tensors: weights_only=True).
        load = lambda name: torch.load(self.dir / name, weights_only=True).float()  # noqa: E731
        states = load("states.pth")                                      # (N, T_max, 5)
        actions = load("rel_actions.pth") / PUSHT_STATS["action_scale"]  # scaled back up by the env
        with open(self.dir / "seq_lengths.pkl", "rb") as f:              # a pickled list of N ints
            self.seq_lengths = [int(x) for x in pickle.load(f)]          # plain ints, whatever type was pickled
        shapes = self.dir / "shapes.pkl"                                 # which object each episode pushes
        if shapes.exists():                                              # all "T" for pusht_noise when absent
            with open(shapes, "rb") as f:
                self.shapes = pickle.load(f)
        else:
            self.shapes = ["T"] * len(states)

        if n_episodes is not None and n_episodes < 1:                    # negative values would silently slice from the end
            raise ValueError(f"n_episodes must be >= 1 or None; got {n_episodes}")
        n = n_episodes if n_episodes is not None else len(states)        # None means every episode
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
        if self.cache_dir is not None:                                   # fail now, not hours into training
            self.check_cache()

    def __len__(self) -> int:
        """Number of episodes."""
        return len(self.seq_lengths)

    def video_path(self, idx: int) -> Path:
        """The episode's mp4, named as in pusht_noise (3-digit index, more digits past 999)."""
        return self.dir / "obses" / f"episode_{idx:03d}.mp4"

    def cache_path(self, idx: int) -> Path:
        """Where kwm.data.cache writes this episode's tokens: <cache>/<split>/episode_00000.npy."""
        assert self.cache_dir is not None  # only meaningful when a cache folder is set
        return self.cache_dir / self.dir.name / f"episode_{idx:05d}.npy"

    def check_cache(self) -> None:
        """Check that every kept episode has a readable cached ``.npy`` with at least ``seq_lengths[i]`` frames.

        Without this check a partial cache (an interrupted or ``--episodes N``
        build) only fails when a batch first draws an uncached episode, which
        can be hours into a run. Only each file's header is read
        (``mmap_mode="r"``), so checking every pusht_noise episode takes
        seconds. Only the first ``n_episodes`` episodes are checked, so a
        small cache works with a matching ``data.n_episodes``.

        Raises:
            FileNotFoundError: listing how many episodes are missing,
                unreadable or too short, the first few of each, and the
                command that builds the rest (``kwm.data.cache`` skips
                episodes it already wrote).
        """
        missing, unreadable, short = [], [], []                          # episode indices with each problem
        for idx, length in enumerate(self.seq_lengths):                  # length: env steps = video frames
            path = self.cache_path(idx)                                  # <cache>/<split>/episode_00000.npy
            if not path.exists():
                missing.append(idx)
                continue
            try:
                n_frames = np.load(path, mmap_mode="r").shape[0]         # reads the header, not the tokens
            except (OSError, ValueError, EOFError, IndexError):          # empty, 0-D, truncated, or corrupt .npy file
                unreadable.append(idx)
                continue
            if n_frames < length:                                        # windows near the end would read past it
                short.append(idx)
        if missing or unreadable or short:
            split_dir = self.cache_dir / self.dir.name
            raise FileNotFoundError(
                f"token cache {split_dir} is incomplete for {len(self)} episodes: {len(missing)} missing "
                f"(first {missing[:5]}), {len(unreadable)} unreadable (first {unreadable[:5]}), {len(short)} with "
                f"fewer frames than the episode (first {short[:5]}). Delete any unreadable or short files, then build "
                f"the rest with `python -m kwm.data.cache --root {self.dir.parent} --out {self.cache_dir}`, or set "
                f"data.n_episodes to the number of episodes cached")

    def visual(self, idx: int, frames: np.ndarray) -> torch.Tensor:
        """Visual input for the given env-step indices: tokens if cached, else preprocessed images."""
        if self.cache_dir is not None:  # cached tokens
            path = self.cache_path(idx)
            if not path.exists():
                raise FileNotFoundError(f"cached tokens not found at {path}")
            # Memory-mapped .npy: pages in only the requested frames instead of the whole episode.
            arr = np.load(path, mmap_mode="r")[frames]
            return torch.from_numpy(np.array(arr, dtype=np.float32))
        # Decode only through frames[-1] and convert only the window's frames to RGB24 -> (len(frames), 3, 224, 224).
        video = read_video(self.video_path(idx), frames=frames)
        return preprocess_frames(torch.from_numpy(video))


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
        # An episode of length T gives T - span + 1 windows. Stored as a compact int32
        # array instead of millions of Python tuples so spawned DataLoader workers
        # serialize it in milliseconds and use ~10x less RAM.
        counts = [max(T - span + 1, 0) for T in trajs.seq_lengths]
        slices = np.empty((sum(counts), 2), dtype=np.int32)
        offset = 0
        for i, n_win in enumerate(counts):
            if n_win:
                slices[offset : offset + n_win, 0] = i
                slices[offset : offset + n_win, 1] = np.arange(n_win, dtype=np.int32)
                offset += n_win
        self.slices = slices

    def __len__(self) -> int:
        """Number of windows over all episodes."""
        return len(self.slices)

    def __getitem__(self, k: int) -> dict[str, Any]:
        """Window number k, in the layout shown in the class docstring (no batch axis yet)."""
        i, start = int(self.slices[k, 0]), int(self.slices[k, 1])  # episode index and first env step of the window
        end = start + self.num_frames * self.frameskip             # one past the last env step (start + 20)
        frames = np.arange(start, end, self.frameskip)             # e.g. [start, start+5, start+10, start+15]
        t = self.trajs                                             # short name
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
    # Check against PushTDataConfig so unknown keys or wrong types fail loudly even when called directly.
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(PushTDataConfig), dict(data_cfg)))
    out = {}                         # split name -> PushTWindows
    for split in ("train", "val"):   # pusht_noise is already split on disk
        # Cache folder only when data.use_cache is true
        trajs = PushTTrajectories(Path(cfg.root) / split, cache_dir=cfg.cache if cfg.use_cache else None,
                                  n_episodes=cfg.n_episodes)
        # Cut into windows the model asked for
        out[split] = PushTWindows(trajs, num_frames=num_frames, frameskip=frameskip)
    return out
