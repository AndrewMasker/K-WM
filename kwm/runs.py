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
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def output_dir() -> Path:
    """The folder Hydra made for this run (or the current folder outside Hydra)."""
    try:
        from hydra.core.hydra_config import HydraConfig

        return Path(HydraConfig.get().runtime.output_dir)
    except ValueError:
        return Path.cwd()


def save_config(run_dir: Path, cfg: DictConfig) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))


def log_metrics(run_dir: Path, record: dict[str, Any]) -> None:
    record = {"time": time.time(), **{k: (v.item() if torch.is_tensor(v) else v) for k, v in record.items()}}
    with open(run_dir / "metrics.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Weights worth saving: models with frozen pretrained parts can leave them out."""
    fn = getattr(model, "trainable_state_dict", None)
    return fn() if fn is not None else model.state_dict()


def save_checkpoint(run_dir: Path, model, optimizers, epoch: int, step: int, keep_epoch: bool = True) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_state(model), "optimizers": [o.state_dict() for o in optimizers], "epoch": epoch, "step": step}
    path = ckpt_dir / "last.pt"
    torch.save(payload, path)
    if keep_epoch:
        torch.save(payload, ckpt_dir / f"epoch_{epoch}.pt")
    return path


def load_run(run_dir: str | Path, checkpoint: str = "last.pt", map_location: str = "cpu"):
    """Rebuild (config, model) from a run folder, with weights from checkpoints/<checkpoint>.

    The model is built by name from the saved ``model`` config, then the
    saved weights are loaded. Keys missing from the checkpoint are allowed
    only if the model says they are frozen pretrained weights it loads
    itself (``encoder.*`` for DINO-WM).
    """
    from kwm.registry import build_model

    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
    payload = torch.load(run_dir / "checkpoints" / checkpoint, map_location=map_location, weights_only=True)
    result = model.load_state_dict(payload["model"], strict=False)
    frozen = set(model.state_dict()) - set(model_state(model))
    bad_missing = [k for k in result.missing_keys if k not in frozen]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint does not match the model: missing {bad_missing}, unexpected {result.unexpected_keys}")
    return cfg, model
