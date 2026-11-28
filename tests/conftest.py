"""Shared test fixtures, such as composing configs and building a small model.

``fake_pusht`` writes a tiny dataset in pusht_noise's exact layout, with
episodes rendered by the real Push-T simulator, so the loader, cache, train
and plan code all run on CPU without downloading anything. ``fake_dino``
replaces torch.hub's DINOv2 with a tiny stand-in that still returns 14 px
patch tokens.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


class FakeDino(nn.Module):
    """Stands in for DINOv2: 14 px patches, mean colour per patch -> num_features dims."""

    patch_size = 14
    num_features = 8

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(3, self.num_features)

    def forward_features(self, x):
        p = nn.functional.avg_pool2d(x, self.patch_size).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": self.proj(p)}


@pytest.fixture
def fake_dino(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: FakeDino())
    return FakeDino


def write_video(path: Path, frames: np.ndarray, fps: int = 10) -> None:
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def make_fake_pusht(root: Path, episodes: dict[str, int], length: int = 40, seed: int = 0) -> Path:
    """Render random pushing episodes with the real simulator and save them like pusht_noise."""
    from kwm.envs.pusht import PushTEnv

    rng = np.random.default_rng(seed)
    env = PushTEnv()
    for split, n in episodes.items():
        d = root / split
        (d / "obses").mkdir(parents=True)
        states = np.zeros((n, length, 5), np.float32)
        vels = np.zeros((n, length, 2), np.float32)
        acts = np.zeros((n, length, 2), np.float32)
        for i in range(n):
            init = np.array([rng.uniform(150, 350), rng.uniform(150, 350), 256, 300, rng.uniform(0, 6.28), 0, 0])
            a = rng.normal(0, 0.2, size=(length, 2))  # dataset units (pixels / 100)
            obs, st = env.rollout(i, init, a[:-1])
            states[i], vels[i], acts[i] = st[:, :5], st[:, 5:], a * 100  # rel_actions are in pixels
            write_video(d / "obses" / f"episode_{i:03d}.mp4", obs["visual"])
        torch.save(torch.from_numpy(states), d / "states.pth")
        torch.save(torch.from_numpy(vels), d / "velocities.pth")
        torch.save(torch.from_numpy(acts), d / "rel_actions.pth")
        with open(d / "seq_lengths.pkl", "wb") as f:
            pickle.dump([length] * n, f)
    return root


@pytest.fixture(scope="session")
def fake_pusht(tmp_path_factory) -> Path:
    return make_fake_pusht(tmp_path_factory.mktemp("pusht_noise"), {"train": 3, "val": 2})
