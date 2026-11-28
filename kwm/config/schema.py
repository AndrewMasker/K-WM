"""Top-level config schemas.

Two layers of checking keep a mistyped key from silently doing nothing:

1. The top level (``train``, ``seed``, ``run`` ...) is a structured config
   registered with Hydra, so a bad key fails when the config is composed.
2. Each component group (``model``, ``data``, ``loss``, ``planner``, ``suite``)
   is checked by :func:`validate` against the schema its registry entry declares,
   before anything is built. Hydra itself also refuses overrides of keys that do
   not exist unless they are prefixed with ``+``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig

from kwm import registry as R


@dataclass
class TrainSettings:
    steps: int = 200_000
    batch_size: int = 16
    window: int = 32                 # T, steps of backprop through time per window
    lr: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 100.0
    log_every: int = 100
    ckpt_every: int = 10_000
    device: str = "auto"             # auto | cpu | cuda
    num_workers: int = 0


@dataclass
class TrainConfig:
    name: str = MISSING              # run name, sets runs/<name>/<date>/
    seed: int = 0
    train: TrainSettings = field(default_factory=TrainSettings)
    data: Any = MISSING
    model: Any = MISSING
    loss: Any = MISSING
    planner: Any = MISSING


@dataclass
class EvalConfig:
    name: str = MISSING
    seed: int = 0
    run: Optional[str] = None        # a runs/<name>/<date> directory; its config rebuilds the model
    checkpoint: str = "last.pt"
    results_dir: str = "results"
    device: str = "auto"
    suite: Any = MISSING
    planner: Any = MISSING
    # Used only without ``run``: build the model straight from an experiment
    # config, e.g. a pretrained baseline that loads its own weights.
    data: Any = MISSING
    model: Any = MISSING
    loss: Any = None
    train: TrainSettings = field(default_factory=TrainSettings)


def register_configs() -> None:
    cs = ConfigStore.instance()
    cs.store(name="train_schema", node=TrainConfig)
    cs.store(name="eval_schema", node=EvalConfig)


# group key -> registry used to check it
_GROUPS = {
    "data": "DATASETS",
    "model": "MODELS",
    "planner": "PLANNERS",
    "suite": "SUITES",
    "loss": "LOSS_SETS",
}


def validate(cfg: DictConfig) -> dict[str, Any]:
    """Check every component group against its registered schema.

    Returns the typed dataclasses by group. Raises on an unknown component name,
    an unknown key or a wrongly typed value.
    """
    import kwm.components  # noqa: F401  (fills the registries)

    typed: dict[str, Any] = {}
    for key, reg_name in _GROUPS.items():
        node = cfg.get(key)
        if node is None:
            continue
        typed[key] = getattr(R, reg_name).parse(node)
    return typed
