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

What happens when you run it::

    configs/train.yaml + experiment=... + overrides   (Hydra composes one config)
      -> build_model(cfg.model)                         registry: name -> model (kwm/components.py)
      -> model.configure_optimizers()
      -> model.train_window() -> build_datasets(...)    windows of (frames, frameskip)
      -> for each epoch: for each batch:
             loss, parts = model.loss(batch); backward; step every optimizer
         then validation loss, then save checkpoints/last.pt and epoch_N.pt

For K-WM: this is where K-WM plugs in without any change to this file.
kwm/models/kwm/model.py needs ``loss``, ``configure_optimizers`` and
``train_window``, and a builder registered under ``kwm`` in
kwm/components.py (configs/model/kwm.yaml has ``name: kwm``). Return the
individual loss terms as ``parts`` so they are logged. One thing to decide
when writing it: ``build_model`` is given only ``cfg.model`` (the ``norm``
choice is already inside it, at ``model.norm``, from configs/model/norm/), while the loss weights
live in the separate ``cfg.loss`` group (configs/loss/kwm_default.yaml), so
they have to reach the model some other way, for example by passing
``cfg.loss`` to the builder too. Note that ``loss(batch)`` sees a whole window at once, so K-WM's
per-step filtering loop (P, C, F over the window, training.md "Training
loop") runs inside ``loss``.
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

register_schemas()          # must happen before @hydra.main composes the config


def seed_everything(seed: int) -> None:
    """Seed Python's, NumPy's and torch's global random number generators."""
    random.seed(seed)        # Python's random (used by the plan suite's goal sampling)
    np.random.seed(seed)     # NumPy's global RNG
    torch.manual_seed(seed)  # torch, on CPU and every GPU: weight init, dropout, shuffling


def pick_device(name: str) -> torch.device:
    """"auto" -> cuda if a GPU is visible, else cpu; anything else is passed to torch.device."""
    if name == "auto":  # the default in the schema
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(x: Any, device: torch.device) -> Any:
    """Move a tensor, or every tensor in a (nested) dict, to ``device``. Anything else is returned as is."""
    if torch.is_tensor(x):   # a leaf: move it
        # non_blocking lets the copy overlap with compute when the batch is in pinned memory.
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):  # batches are nested dicts: {"obs": {"visual", "proprio"}, "action", "state"}
        return {k: to_device(v, device) for k, v in x.items()}
    return x


@torch.no_grad()
def evaluate(model, loader, device , amp , max_batches: int | None) -> dict[str, float]:
    """Average each loss part over (up to ``max_batches``) validation batches. Keys get a ``val_`` prefix."""
    model.eval()                                          # dropout off
    totals: dict[str, float] = {}                         # running sum of each loss part
    n = 0                                                 # batches seen
    for i, batch in enumerate(loader):                    # i counts batches from 0
        if max_batches is not None and i >= max_batches:  # train.val_batches caps validation time
            break                                         # enough batches
        with torch.autocast(**amp):
            _,parts = model.loss(to_device(batch, device))# the same loss as training, without backward
        for k, v in parts.items():                        # e.g. z_loss, z_visual_loss, z_proprio_loss
            totals[k] = totals.get(k, 0.0) + v.item()     # .item(): 0-dim tensor -> Python float
        n += 1                                            # one more batch
    return {f"val_{k}": v / max(n, 1) for k, v in totals.items()}


def train(cfg: DictConfig) -> dict[str, float]:
    """Train the model named in ``cfg.model`` and return the last logged metrics (train and val).

    ``cfg`` is the composed train config (configs/train.yaml); tests call
    this directly with a config from ``hydra.compose``.
    """
    seed_everything(cfg.seed)                                   # same seed, same run (up to GPU nondeterminism)
    run_dir = output_dir()                                      # runs/<name>/<time>/, made by Hydra
    save_config(run_dir, cfg)                                   # first, so even a crashed run records what it was
    t = cfg.train                                               # the train: block (TrainSettings in kwm/config/schema.py)
    device = pick_device(t.device)                              # cuda or cpu
    if t.precision not in ("fp32" , "tf32" , "bf16"):
        raise ValueError(f"train.precision must be fp32, tf32, or bf16. Got {t.precision!r}")
    if t.precision in ("tf32" , "bf16"):
        torch.set_float32_matmul_precision("high")
    amp = dict(device_type=device.type , dtype=torch.bfloat16 , enabled = (t.precision == "bf16" and device.type == "cuda"))

    # to_container(resolve=True) turns the OmegaConf node into a plain dict and
    # fills in ${...} interpolations such as action_dim: ${data.action_dim}.
    model = build_model(OmegaConf.to_container(cfg.model, resolve=True)).to(device)
    optimizers = model.configure_optimizers()                   # the model decides its optimizers and learning rates
    frames, frameskip = model.train_window()                    # (4, 5) for DINO-WM
    # {"train": ..., "val": ...}
    data = build_datasets(OmegaConf.to_container(cfg.data, resolve=True), frames, frameskip)
    # Shuffle and drop the last incomplete batch only for training;
    # pin_memory speeds up host -> GPU copies.
    loaders = {
        split: DataLoader(ds, batch_size=t.batch_size, shuffle=(split == "train"), num_workers=t.num_workers,
                          drop_last=(split == "train"), pin_memory=device.type == "cuda")
        for split, ds in data.items()                           # one loader per split
    }
    print(f"run dir {run_dir}; {len(data['train'])} train / {len(data['val'])} val windows; device {device}")

    step, last = 0, {}                                          # optimizer steps so far; latest logged metrics
    # train.steps (smoke tests) overrides the epoch count: run until that many steps.
    epochs = t.epochs if t.steps is None else math.inf
    epoch = 0                                                   # counted from 1 inside the loop
    # One pass over the training windows per iteration
    while epoch < epochs and (t.steps is None or step < t.steps):
        epoch += 1                                              # this epoch's number
        model.train()                                           # dropout on (the frozen encoder ignores this, see encoder.py)
        for batch in loaders["train"]:                          # batch: the dict layout of PushTWindows with a leading batch axis
            with torch.autocast(**amp):
                loss,parts = model.loss(to_device(batch,device))# forward pass: scalar loss plus named parts
            # The usual three steps, for every optimizer the model asked for:
            # clear old gradients, backpropagate, update the parameters.
            for o in optimizers:
                o.zero_grad(set_to_none=True)                   # None instead of zeros: a little faster
            loss.backward()                                     # gradients for every parameter that requires them
            for o in optimizers:                                # then update
                o.step()                                        # AdamW update of its parameter group
            step += 1                                           # one more optimizer step
            if step % t.log_every == 0 or step == 1:            # log the first step and every log_every-th
                last = {k: v.item() for k, v in parts.items()}  # tensors -> floats for JSON
                log_metrics(run_dir, {"epoch": epoch, "step": step, **last})  # append a line to metrics.jsonl
                print(f"epoch {epoch} step {step} " + " ".join(f"{k} {v:.4f}" for k, v in last.items()))
            if t.steps is not None and step >= t.steps:         # step budget reached mid-epoch
                break                                           # leave the epoch early; validation and checkpoint still run below
        val = evaluate(model, loaders["val"], device , amp , t.val_batches)  # average validation loss parts
        log_metrics(run_dir, {"epoch": epoch, "step": step, **val})  # one line per epoch
        print(f"epoch {epoch} " + " ".join(f"{k} {v:.4f}" for k, v in val.items()))
        save_checkpoint(run_dir, model, optimizers, epoch, step)  # last.pt and epoch_N.pt
        last.update(val)                                        # return value: last train metrics plus this epoch's validation
    return last


# Hydra parses the command line (experiment=..., key=value overrides),
# composes configs/train.yaml with them, creates the run folder and calls main.
@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """``python -m kwm.train``: Hydra builds ``cfg`` from configs/ and the command line."""
    train(cfg)  # everything happens in train(), which tests call directly


if __name__ == "__main__":  # run as `python -m kwm.train`
    main()
