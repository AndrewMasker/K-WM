"""Training entry point: python -m kwm.train experiment=<name> (see docs/subsystems/training.md).

Examples::

    # Retrain DINO-WM on Push-T from video, as DINO-WM does
    python -m kwm.train experiment=dino_wm_pusht
    # ... or from cached DINOv2 tokens (build them first with kwm.data.cache)
    python -m kwm.train experiment=dino_wm_pusht data.use_cache=true model.load_encoder=false

The loop is model-agnostic. It needs four things from the model:
``loss(batch) -> (loss, parts)``, ``configure_optimizers() -> [optimizers]``,
``train_window() -> (frames, frameskip)`` for the data windows, and
optionally ``trainable_state_dict()`` for what to save. The ``loss`` config
group is not used by models that define their own loss (DINO-WM).
"""

from __future__ import annotations

import math
import random
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from kwm.config.schema import register_schemas
from kwm.data.datasets import build_datasets
from kwm.registry import build_model
from kwm.runs import log_metrics, output_dir, save_checkpoint, save_config

register_schemas()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(x: Any, device: torch.device) -> Any:
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int | None) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    n = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        _, parts = model.loss(to_device(batch, device))
        for k, v in parts.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        n += 1
    return {f"val_{k}": v / max(n, 1) for k, v in totals.items()}


def train(cfg: DictConfig) -> dict[str, float]:
    seed_everything(cfg.seed)
    run_dir = output_dir()
    save_config(run_dir, cfg)
    t = cfg.train
    device = pick_device(t.device)

    model = build_model(OmegaConf.to_container(cfg.model, resolve=True)).to(device)
    optimizers = model.configure_optimizers()
    frames, frameskip = model.train_window()
    data = build_datasets(OmegaConf.to_container(cfg.data, resolve=True), frames, frameskip)
    loaders = {
        split: DataLoader(ds, batch_size=t.batch_size, shuffle=(split == "train"), num_workers=t.num_workers,
                          drop_last=(split == "train"), pin_memory=device.type == "cuda")
        for split, ds in data.items()
    }
    print(f"run dir {run_dir}; {len(data['train'])} train / {len(data['val'])} val windows; device {device}")

    step, last = 0, {}
    epochs = t.epochs if t.steps is None else math.inf
    epoch = 0
    while epoch < epochs and (t.steps is None or step < t.steps):
        epoch += 1
        model.train()
        for batch in loaders["train"]:
            loss, parts = model.loss(to_device(batch, device))
            for o in optimizers:
                o.zero_grad(set_to_none=True)
            loss.backward()
            for o in optimizers:
                o.step()
            step += 1
            if step % t.log_every == 0 or step == 1:
                last = {k: v.item() for k, v in parts.items()}
                log_metrics(run_dir, {"epoch": epoch, "step": step, **last})
                print(f"epoch {epoch} step {step} " + " ".join(f"{k} {v:.4f}" for k, v in last.items()))
            if t.steps is not None and step >= t.steps:
                break
        val = evaluate(model, loaders["val"], device, t.val_batches)
        log_metrics(run_dir, {"epoch": epoch, "step": step, **val})
        print(f"epoch {epoch} " + " ".join(f"{k} {v:.4f}" for k, v in val.items()))
        save_checkpoint(run_dir, model, optimizers, epoch, step)
        last.update(val)
    return last


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
