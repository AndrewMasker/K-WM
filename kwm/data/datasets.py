"""Datasets of training windows, built by name from the ``data`` config group.

Every dataset item is a dict with ``obs`` (modality -> (T + 1, N_m, d_m)),
``actions`` (T, chunk, d_a), ``proprio`` (T + 1, p) and optionally ``state``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset

from kwm.data.spec import ModalitySpec
from kwm.registry import DATASETS
from kwm.types import Batch


@dataclass
class DataConfig:
    name: str = "???"
    modalities: dict[str, ModalitySpec] = field(default_factory=lambda: {"image": ModalitySpec()})
    action_dim: int = 2
    action_chunk: int = 5
    proprio_dim: int = 2
    state_dim: int = 5


@dataclass
class SyntheticConfig(DataConfig):
    """Random tokens with a little temporal structure, for tests and smoke runs."""

    name: str = "synthetic"
    n_episodes: int = 8
    episode_len: int = 16
    seed: int = 0


@DATASETS.register("synthetic", SyntheticConfig)
class SyntheticDataset(Dataset):
    def __init__(self, cfg: SyntheticConfig, split: str = "train", window: int = 4):
        g = torch.Generator().manual_seed(cfg.seed + (0 if split == "train" else 1))
        self.cfg, self.window = cfg, window
        e, t = cfg.n_episodes, cfg.episode_len + 1
        self.state = torch.randn(e, t, cfg.state_dim, generator=g).cumsum(1) * 0.1
        self.proprio = self.state[..., : cfg.proprio_dim]
        self.actions = torch.randn(e, t - 1, cfg.action_chunk, cfg.action_dim, generator=g).clamp(-1, 1)
        self.obs = {}
        for m, s in cfg.modalities.items():
            proj = torch.randn(cfg.state_dim, s.n_tokens * s.dim, generator=g)
            self.obs[m] = torch.tanh(self.state @ proj).reshape(e, t, s.n_tokens, s.dim)
        self.starts = [(i, j) for i in range(e) for j in range(t - window)]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> dict:
        ep, j = self.starts[i]
        w = slice(j, j + self.window + 1)
        return {
            "obs": {m: x[ep, w] for m, x in self.obs.items()},
            "actions": self.actions[ep, j : j + self.window],
            "proprio": self.proprio[ep, w],
            "state": self.state[ep, w],
        }


@dataclass
class PushTTokensConfig(DataConfig):
    """DINO-WM's ``pusht_noise`` data with frozen-encoder tokens cached on disk."""

    name: str = "pusht_tokens"
    root: str = "data/pusht_noise"
    cache: str = "data/cache/pusht_dinov2_vits14"
    encoder: str = "dinov2_vits14"
    split_ratio: float = 0.9
    frameskip: int = 5
    split_seed: int = 0


@DATASETS.register("pusht_tokens", PushTTokensConfig)
class PushTTokens(Dataset):
    """STUB: windows over cached Push-T tokens. See kwm.data.cache for building the cache."""

    def __init__(self, cfg: PushTTokensConfig, split: str = "train", window: int = 32):
        raise NotImplementedError(
            "Push-T loader: read DINO-WM's pusht_noise trajectories, apply its 90/10 split, "
            "and serve windows of cached tokens"
        )


def build_loader(cfg, split: str, window: int, batch_size: int, num_workers: int = 0,
                 shuffle: Optional[bool] = None) -> DataLoader:
    from kwm.registry import build

    ds = build(DATASETS, cfg, split=split, window=window)
    return DataLoader(ds, batch_size=batch_size, shuffle=split == "train" if shuffle is None else shuffle,
                      num_workers=num_workers, collate_fn=Batch.collate, drop_last=split == "train")
