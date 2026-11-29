"""Run and result directories: saving configs, checkpoints, metrics and results (see docs/subsystems/training.md).

A training run lives in ``runs/<name>/<YYYYmmdd_HHMMSS>/`` (Hydra creates it,
see configs/train.yaml)::

    config.yaml            the fully resolved config, used to rebuild the model
    metrics.jsonl          one JSON line per log step and per epoch
    checkpoints/last.pt    {"model", "optimizers", "epoch", "step"}
    checkpoints/epoch_N.pt the same, kept for every epoch
    .hydra/                Hydra's own copy of the config and overrides

``load_run`` rebuilds a model from such a folder, which is what
``python -m kwm.eval run=<folder>`` does.

Two kinds of checkpoint exist in this repo, and they are loaded differently:

- Run checkpoints written here (``checkpoints/last.pt``): a plain state dict,
  loaded by ``load_run`` with ``weights_only=True`` (safe).
- DINO-WM's released ``model_latest.pth``: pickled whole modules, loaded by
  ``load_released_checkpoint`` in kwm/models/dino_wm/model.py (needs trust).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from omegaconf import DictConfig, OmegaConf


def output_dir() -> Path:
    """The folder Hydra made for this run (or the current folder outside Hydra)."""
    try:
        from hydra.core.hydra_config import HydraConfig

        return Path(HydraConfig.get().runtime.output_dir)
    except ValueError:  # HydraConfig.get() raises this when Hydra is not running (tests, notebooks)
        return Path.cwd()


def save_config(run_dir: Path, cfg: DictConfig) -> None:
    """Write the fully resolved config to <run_dir>/config.yaml (interpolations filled in)."""
    run_dir.mkdir(parents=True, exist_ok=True)  # Hydra usually made it already
    # Resolve=True writes values, not ${...} references
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))


def log_metrics(run_dir: Path, record: dict[str, Any]) -> None:
    """Append one JSON line (with a timestamp) to <run_dir>/metrics.jsonl. Tensors become numbers."""
    record = {"time": time.time(), **{k: (v.item() if torch.is_tensor(v) else v) for k, v in record.items()}}
    with open(run_dir / "metrics.jsonl", "a") as f:  # append: one file for the whole run
        f.write(json.dumps(record) + "\n")           # JSON Lines: one object per line


def model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Weights worth saving: models with frozen pretrained parts can leave them out."""
    # Duck typing: use the model's own method if it has one, else everything.
    fn = getattr(model, "trainable_state_dict", None)
    return fn() if fn is not None else model.state_dict()


def save_checkpoint(run_dir: Path, model, optimizers, epoch: int, step: int, keep_epoch: bool = True) -> Path:
    """Save weights, optimizer states, epoch and step to checkpoints/last.pt (and epoch_N.pt). Returns last.pt's path."""
    ckpt_dir = run_dir / "checkpoints"           # runs/<name>/<time>/checkpoints
    ckpt_dir.mkdir(parents=True, exist_ok=True)  # create on the first save
    payload = {"model": model_state(model), "optimizers": [o.state_dict() for o in optimizers], "epoch": epoch, "step": step}
    path = ckpt_dir / "last.pt"                  # always the newest
    torch.save(payload, path)                    # overwrite last.pt
    if keep_epoch:                               # also keep a copy per epoch, to evaluate earlier epochs later
        torch.save(payload, ckpt_dir / f"epoch_{epoch}.pt")
    return path


def load_run(run_dir: str | Path, checkpoint: str = "last.pt", map_location: str = "cpu",
             overrides: Sequence[str] = ()):
    """Rebuild (config, model) from a run folder, with weights from checkpoints/<checkpoint>.

    ``overrides`` are dotted ``key=value`` strings such as
    ``model.fused_attention=false`` or ``data.root=/mnt/pusht``, applied on
    top of the saved config before the model is built (``python -m kwm.eval``
    passes the command line's ``model.*`` and ``data.*`` overrides). A model
    key the model does not have fails when the model is built; one that
    changes the architecture fails when the weights are loaded.

    The model is built by name from the saved ``model`` config, then the
    saved weights are loaded. Keys missing from the checkpoint are allowed
    only if the model says they are frozen pretrained weights it loads
    itself (``encoder.*`` for DINO-WM).
    """
    from kwm.registry import build_model           # imported here to avoid a circular import at module load

    run_dir = Path(run_dir)                        # accept a str too
    cfg = OmegaConf.load(run_dir / "config.yaml")  # the resolved config the run was trained with
    if overrides:                                  # the command line's model.* / data.* changes
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    model = build_model(OmegaConf.to_container(cfg.model, resolve=True))  # same architecture, random weights
    # Plain tensors only: safe to load
    payload = torch.load(run_dir / "checkpoints" / checkpoint, map_location=map_location, weights_only=True)
    # strict=False so the frozen keys may be missing; every other mismatch is checked by hand below.
    result = model.load_state_dict(payload["model"], strict=False)
    # The keys the model chose not to save (for DINO-WM: encoder.*).
    frozen = set(model.state_dict()) - set(model_state(model))
    # Missing keys that should have been saved
    bad_missing = [k for k in result.missing_keys if k not in frozen]
    if bad_missing or result.unexpected_keys:      # a different architecture than the run trained
        raise RuntimeError(f"checkpoint does not match the model: missing {bad_missing}, unexpected {result.unexpected_keys}")
    return cfg, model
