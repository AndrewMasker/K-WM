"""Run and result directories: saving configs, checkpoints, metrics and results (see docs/subsystems/training.md).

A training run lives in ``runs/<name>/<YYYYmmdd_HHMMSS>/`` (Hydra creates it,
see configs/train.yaml)::

    config.yaml            the fully resolved config, used to rebuild the model
    metrics.jsonl          one JSON line per log step and per epoch
    checkpoints/last.pt    {"model", "optimizers", "epoch", "step"} (resumable)
    checkpoints/best.pt    {"model", "epoch", "step", "val_total_loss"} (weights-only best val checkpoint)
    checkpoints/step_N.pt  {"model", "epoch", "step"} (weights-only snapshot every keep_every_steps)
    checkpoints/epoch_N.pt {"model", "epoch", "step"} (weights-only snapshot every save_every epochs)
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

from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True)
class CheckpointState:
    """Progress metadata returned by ``load_checkpoint`` for resuming training."""

    epoch: int                         # 1-indexed epoch number of this checkpoint
    step: int                          # global optimizer step count completed so far
    step_in_epoch: int = 0             # batches already completed inside ``epoch`` (0 when ``epoch_done``)
    epoch_done: bool = True            # False for mid-epoch checkpoints; resume continues the same epoch
    best_val_loss: float | None = None # lowest val_total_loss seen so far (for checkpoints/best.pt across resume)
    val_total_loss: float | None = None  # validation loss recorded on best.pt snapshots (None on last/step/epoch)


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
    # resolve=True writes values, not ${...} references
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


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` to a temporary file and atomically replace ``path`` so crashes never leave a half-written file."""
    tmp = path.with_name(path.name + ".tmp")  # same directory so replace() stays on one filesystem
    torch.save(payload, tmp)
    tmp.replace(path)                         # atomic rename over any previous file


def load_model_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load saved weights into ``model``, allowing only frozen pretrained keys (excluded by ``model_state``) to be absent."""
    # strict=False so the frozen keys may be missing; every other mismatch is checked by hand below.
    result = model.load_state_dict(state, strict=False)
    # The keys the model chose not to save (for DINO-WM: encoder.*).
    frozen = set(model.state_dict()) - set(model_state(model))
    # Missing keys that should have been saved
    bad_missing = [k for k in result.missing_keys if k not in frozen]
    if bad_missing or result.unexpected_keys:  # a different architecture than the run trained
        raise RuntimeError(f"checkpoint does not match the model: missing {bad_missing}, unexpected {result.unexpected_keys}")


def save_checkpoint(run_dir: Path, model, optimizers, epoch: int, step: int, keep_epoch: bool = False,
                    step_in_epoch: int = 0, epoch_done: bool = True, keep_step: bool = False,
                    best_val_loss: float | None = None) -> Path:
    """Atomically save ``checkpoints/last.pt`` (with optimizers) and optional weights-only ``epoch_N.pt`` / ``step_N.pt``."""
    ckpt_dir = run_dir / "checkpoints"                                 # runs/<name>/<time>/checkpoints
    ckpt_dir.mkdir(parents=True, exist_ok=True)                        # create on the first save
    weights = model_state(model)                                       # trainable weights only (no frozen DINOv2)
    path = ckpt_dir / "last.pt"                                        # always the newest, resumable
    _atomic_save({"model": weights, "optimizers": [o.state_dict() for o in optimizers],
                  "epoch": epoch, "step": step, "step_in_epoch": int(step_in_epoch),
                  "epoch_done": bool(epoch_done), "best_val_loss": best_val_loss}, path)
    if keep_epoch:                                                     # periodic epoch snapshot: weights only (3x smaller than with AdamW)
        _atomic_save({"model": weights, "epoch": epoch, "step": step}, ckpt_dir / f"epoch_{epoch}.pt")
    if keep_step:                                                      # periodic step snapshot: weights only (for mid-epoch / long-epoch runs)
        _atomic_save({"model": weights, "epoch": epoch, "step": step}, ckpt_dir / f"step_{step}.pt")
    return path


def save_best_checkpoint(run_dir: Path, model, epoch: int, step: int, val_loss: float) -> Path:
    """Atomically save weights-only ``checkpoints/best.pt`` when validation loss sets a new best."""
    ckpt_dir = run_dir / "checkpoints"                                 # runs/<name>/<time>/checkpoints
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "best.pt"                                        # lowest val_total_loss seen so far
    _atomic_save({"model": model_state(model), "epoch": epoch, "step": step, "val_total_loss": float(val_loss)}, path)
    return path


def load_checkpoint(path: str | Path, model: torch.nn.Module, optimizers: Sequence[torch.optim.Optimizer] | None = None,
                    map_location: str | torch.device = "cpu") -> CheckpointState:
    """Load model weights (and optimizer states, if requested) from a run checkpoint. Returns ``CheckpointState``."""
    # Plain tensors only: safe to load
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    load_model_state(model, payload["model"])
    if optimizers is not None:
        if "optimizers" not in payload:
            raise KeyError(f"checkpoint {path} has no optimizer states (weights-only snapshot); resume from last.pt instead")
        if len(payload["optimizers"]) != len(optimizers):
            raise RuntimeError(f"checkpoint {path} has {len(payload['optimizers'])} optimizers, model has {len(optimizers)}")
        for opt, state in zip(optimizers, payload["optimizers"], strict=True):
            # Apply the active machine's perf.fused_optimizer choice *before* load_state_dict so PyTorch
            # places optimizer state tensors according to the active fused flag, not the checkpoint's.
            orig_fused = [g.get("fused") for g in opt.param_groups]
            patched = dict(state)
            if "param_groups" in state and len(state["param_groups"]) == len(orig_fused):
                patched["param_groups"] = [
                    ({**sg, "fused": fused} if fused is not None else dict(sg))
                    for sg, fused in zip(state["param_groups"], orig_fused, strict=True)
                ]
            opt.load_state_dict(patched)
            # Align Adam/AdamW scalar step tensors with fused/capturable rules: on param.device when
            # fused or capturable, and on CPU otherwise (avoids per-param CUDA syncs or device crashes).
            for g in opt.param_groups:
                need_param_dev = bool(g.get("fused") or g.get("capturable"))
                for p in g["params"]:
                    st = opt.state.get(p)
                    if not isinstance(st, dict) or not isinstance(st.get("step"), torch.Tensor):
                        continue
                    step_t = st["step"]
                    if need_param_dev:
                        if step_t.device != p.device or step_t.dtype != torch.float32:
                            st["step"] = step_t.to(device=p.device, dtype=torch.float32)
                    elif step_t.device.type != "cpu":
                        st["step"] = step_t.cpu()
    best_raw = payload.get("best_val_loss")
    val_raw = payload.get("val_total_loss")
    return CheckpointState(
        epoch=int(payload["epoch"]),
        step=int(payload["step"]),
        step_in_epoch=int(payload.get("step_in_epoch", 0)),
        epoch_done=bool(payload.get("epoch_done", True)),
        best_val_loss=(None if best_raw is None else float(best_raw)),
        val_total_loss=(None if val_raw is None else float(val_raw)),
    )


def load_run(run_dir: str | Path, checkpoint: str = "last.pt", map_location: str = "cpu",
             overrides: Sequence[str] = (), *, return_state: bool = False):
    """Rebuild (config, model) from a run folder, with weights from checkpoints/<checkpoint>.

    ``overrides`` are dotted ``key=value`` strings such as
    ``model.dropout=0.0`` or ``data.root=/mnt/pusht``, applied on
    top of the saved config before the model is built (``python -m kwm.eval``
    passes the command line's ``model.*`` and ``data.*`` overrides). A model
    key the model does not have fails when the model is built; one that
    changes the architecture fails when the weights are loaded.

    The model is built by name from the saved ``model`` config, then the
    saved weights are loaded. Keys missing from the checkpoint are allowed
    only if the model says they are frozen pretrained weights it loads
    itself (``encoder.*`` for DINO-WM). Pass ``return_state=True`` to also
    receive the ``CheckpointState`` metadata as a third return element.
    """
    from kwm.registry import build_model           # imported here to avoid a circular import at module load

    run_dir = Path(run_dir)                        # accept a str too
    cfg = OmegaConf.load(run_dir / "config.yaml")  # the resolved config the run was trained with
    if overrides:                                  # the command line's model.* / data.* changes
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    # If the run was fine-tuned from a base checkpoint (e.g. model_latest.pth),
    # skip reloading that old file: checkpoints/<checkpoint> overwrites all weights next.
    if isinstance(model_cfg, dict) and model_cfg.get("checkpoint"):
        model_cfg["checkpoint"] = None
    model = build_model(model_cfg)                 # same architecture, random weights
    state = load_checkpoint(run_dir / "checkpoints" / checkpoint, model, map_location=map_location)
    if return_state:
        return cfg, model, state
    return cfg, model
