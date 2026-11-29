"""Shared test fixtures, such as composing configs and building a small model.

``fake_pusht`` writes a tiny dataset in pusht_noise's exact layout, with
episodes rendered by the real Push-T simulator, so the loader, cache, train
and plan code all run on CPU without downloading anything. ``fake_dino``
replaces torch.hub's DINOv2 with a tiny stand-in that still returns 14 px
patch tokens.

pytest loads this file automatically before the tests in this folder, and
any test can ask for a fixture just by naming it as an argument, e.g.
``def test_x(fake_pusht, fake_dino): ...``.

For K-WM: the same fixtures let K-WM's tests run its model on real Push-T
frames on CPU. ``FakeDino`` has 8-dim tokens, so a test model built from it
uses ``visual_dim=8`` (see TINY_MODEL in tests/test_pipeline.py).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]  # the repository root (tests/ is one level down)


class FakeDino(nn.Module):
    """Stands in for DINOv2: 14 px patches, mean colour per patch -> num_features dims.

    Has the two things ``DinoV2Encoder`` uses from the real backbone: the
    attributes ``patch_size`` / ``num_features`` and ``forward_features``
    returning ``{"x_norm_patchtokens": (n, patches, num_features)}``.
    """

    patch_size = 14   # read by DinoV2Encoder, like the real model's attribute
    num_features = 8  # token width (DINOv2 ViT-S has 384)

    def __init__(self):
        """One Linear(3 -> 8), seeded so every FakeDino is identical."""
        super().__init__()
        torch.manual_seed(0)                         # the same projection every time it is built
        self.proj = nn.Linear(3, self.num_features)  # RGB mean -> 8 numbers

    def forward_features(self, x):
        """(n, 3, 196, 196) -> {"x_norm_patchtokens": (n, 196, 8)}, like DINOv2's output dict."""
        # (n, 3, 196, 196) -> average each 14 x 14 block -> (n, 3, 14, 14)
        # -> flatten the grid (n, 3, 196) -> one token per patch (n, 196, 3).
        p = nn.functional.avg_pool2d(x, self.patch_size).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": self.proj(p)}


@pytest.fixture
def fake_dino(monkeypatch):
    """Make ``torch.hub.load`` return a FakeDino for the duration of one test (no download)."""
    # monkeypatch undoes the change automatically when the test ends.
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: FakeDino())
    return FakeDino


def write_video(path: Path, frames: np.ndarray, fps: int = 10) -> None:
    """Write (T, H, W, 3) uint8 frames to an mp4, as pusht_noise stores episodes."""
    import av

    with av.open(str(path), "w") as out:            # open an mp4 container for writing
        stream = out.add_stream("mpeg4", rate=fps)  # one video stream, MPEG-4 codec
        stream.width, stream.height = frames.shape[2], frames.shape[1]  # frames are (T, H, W, 3)
        stream.pix_fmt = "yuv420p"                  # the usual pixel format for mp4 (lossy colour, fine for tests)
        for f in frames:                            # encode frame by frame
            for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(packet)                     # write encoded packets into the file
        for packet in stream.encode():              # flush frames still buffered in the encoder
            out.mux(packet)


def make_fake_pusht(root: Path, episodes: dict[str, int], length: int = 40, seed: int = 0) -> Path:
    """Render random pushing episodes with the real simulator and save them like pusht_noise."""
    from kwm.envs.pusht import PushTEnv

    rng = np.random.default_rng(seed)                                    # a private RNG: the fake dataset is the same every run
    env = PushTEnv()                                                     # the real simulator renders the frames
    for split, n in episodes.items():                                    # e.g. {"train": 3, "val": 2}
        d = root / split                                                 # e.g. <tmp>/pusht_noise/train
        (d / "obses").mkdir(parents=True)                                # videos go in obses/
        states = np.zeros((n, length, 5), np.float32)                    # agent x, y, T x, y, angle
        vels = np.zeros((n, length, 2), np.float32)                      # agent vx, vy
        acts = np.zeros((n, length, 2), np.float32)                      # rel_actions, in pixels
        for i in range(n):                                               # one random pushing episode at a time
            # Agent somewhere central, T at (256, 300), random angle, at rest
            init = np.array([rng.uniform(150, 350), rng.uniform(150, 350), 256, 300, rng.uniform(0, 6.28), 0, 0])
            a = rng.normal(0, 0.2, size=(length, 2))                     # dataset units (pixels / 100)
            # length - 1 actions give `length` frames; the last action is stored but never executed.
            obs, st = env.rollout(i, init, a[:-1])
            states[i], vels[i], acts[i] = st[:, :5], st[:, 5:], a * 100  # rel_actions are in pixels
            # Same file name pattern as pusht_noise
            write_video(d / "obses" / f"episode_{i:03d}.mp4", obs["visual"])
        torch.save(torch.from_numpy(states), d / "states.pth")           # the same files pusht_noise has
        torch.save(torch.from_numpy(vels), d / "velocities.pth")
        torch.save(torch.from_numpy(acts), d / "rel_actions.pth")
        with open(d / "seq_lengths.pkl", "wb") as f:                     # every fake episode has the same length
            pickle.dump([length] * n, f)
    return root


@pytest.fixture(scope="session")
def fake_pusht(tmp_path_factory) -> Path:
    """A fake pusht_noise with 3 train and 2 val episodes of 40 steps, made once per test session."""
    return make_fake_pusht(tmp_path_factory.mktemp("pusht_noise"), {"train": 3, "val": 2})
