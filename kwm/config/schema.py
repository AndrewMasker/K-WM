"""Typed dataclass schemas for the top-level train and eval configs, and validation of each config group.

Hydra merges these schemas under the YAML (``- train_schema`` / ``- eval_schema``
at the top of configs/train.yaml and configs/eval.yaml), so a misspelled
top-level key such as ``sede=1`` fails at startup instead of being ignored.

The group contents (data, model, planner, ...) are typed ``Any`` here: each
component checks its own settings when it is built (``DinoWM.from_config``
ignores unknown keys, and the registry rejects unknown names).

How it fits together: the dataclass fields below are the allowed top-level
keys and their types. Hydra reads ``- train_schema`` in configs/train.yaml,
starts from ``TrainSchema()`` and merges the YAML on top, so ``seed=abc`` or
``train.batch_size=lots`` is a type error and an unknown key is an error.
``register_schemas()`` must run before Hydra composes, which is why
kwm/train.py and kwm/eval.py call it at import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore


@dataclass
class TrainSettings:
    """The ``train:`` block of the train config: loop settings shared by every model."""

    epochs: int = 100                 # DINO-WM: 100 epochs
    steps: Optional[int] = None       # stop after this many optimizer steps (smoke tests)
    batch_size: int = 32              # DINO-WM: 32
    num_workers: int = 4
    device: str = "auto"              # auto = cuda if available
    log_every: int = 50
    val_batches: int = 50             # validation batches per epoch; null = all
    window: Optional[int] = None      # K-WM's training window (unused by DINO-WM)


@dataclass
class TrainSchema:
    """Top level of configs/train.yaml after composition."""

    name: str = "default"
    seed: int = 0
    data: Any = None
    model: Any = None
    loss: Any = None
    planner: Any = None
    train: TrainSettings = field(default_factory=TrainSettings)


@dataclass
class EvalSchema:
    """Top level of configs/eval.yaml after composition."""

    name: str = "eval"
    seed: int = 0
    run: Optional[str] = None         # a run folder from kwm.train; its saved config wins
    checkpoint: str = "last.pt"
    results_dir: str = "results"
    device: str = "auto"
    data: Any = None
    model: Any = None
    loss: Any = None
    planner: Any = None
    suite: Any = None
    train: Any = None                 # present in saved run configs


def register_schemas() -> None:
    """Put the schemas in Hydra's ConfigStore under the names the YAML defaults lists use."""
    cs = ConfigStore.instance()
    cs.store(name="train_schema", node=TrainSchema)
    cs.store(name="eval_schema", node=EvalSchema)
