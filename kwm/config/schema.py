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

    epochs: int = 100             # DINO-WM: 100 epochs
    steps: Optional[int] = None   # stop after this many optimizer steps (smoke tests)
    batch_size: int = 32          # DINO-WM: 32
    num_workers: int = 4          # DataLoader worker processes; 0 = load in the main process
    device: str = "auto"          # auto = cuda if available
    log_every: int = 50           # log training metrics every N optimizer steps
    val_batches: int = 50         # validation batches per epoch; null = all
    window: Optional[int] = None  # K-WM's training window (unused by DINO-WM)
    precision: str = "fp32"


@dataclass
class TrainSchema:
    """Top level of configs/train.yaml after composition."""

    name: str = "default"                                        # run name: runs/<name>/<time>/
    seed: int = 0                                                # passed to seed_everything
    data: Any = None                                             # the data group (configs/data/)
    model: Any = None                                            # the model group (configs/model/), with norm inside it
    loss: Any = None                                             # the loss group (configs/loss/)
    planner: Any = None                                          # the planner group (configs/planner/)
    train: TrainSettings = field(default_factory=TrainSettings)  # a fresh TrainSettings per config


@dataclass
class EvalSchema:
    """Top level of configs/eval.yaml after composition."""

    name: str = "eval"            # prefix of the results file
    seed: int = 0                 # passed to seed_everything
    run: Optional[str] = None     # a run folder from kwm.train; its saved config wins
    checkpoint: str = "last.pt"   # which file in <run>/checkpoints/ to load
    results_dir: str = "results"  # where the results JSON goes
    out_stem: Optional[str] = None  # set by kwm.eval: results/<name>_<suite>_<time>, the JSON and the suite's folder
    device: str = "auto"          # cuda if available
    data: Any = None              # replaced by the run's data config when run= is given
    model: Any = None             # replaced by the run's model config when run= is given
    loss: Any = None              # unused by eval today; present so configs compose
    planner: Any = None           # the planner the suite uses
    suite: Any = None             # the suite group (configs/suite/)
    train: Any = None             # present in saved run configs


def register_schemas() -> None:
    """Put the schemas in Hydra's ConfigStore under the names the YAML defaults lists use."""
    cs = ConfigStore.instance()                      # Hydra's global registry of in-code configs
    cs.store(name="train_schema", node=TrainSchema)  # referenced as `- train_schema` in configs/train.yaml
    cs.store(name="eval_schema", node=EvalSchema)    # referenced as `- eval_schema` in configs/eval.yaml
    # Group schemas: each YAML lists its schema first in `defaults`, so the
    # dataclass holds every key and default, and a typo fails at startup.
    from kwm.models.dino_wm.config import CEMConfig, DinoWMConfig  # torch-free
    cs.store(group="model", name="dino_wm_schema", node=DinoWMConfig)       # configs/model/dino_wm.yaml
    cs.store(group="planner", name="dino_wm_cem_schema", node=CEMConfig)    # configs/planner/dino_wm_cem.yaml
