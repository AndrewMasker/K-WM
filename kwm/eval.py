"""Evaluation entry point: python -m kwm.eval [run=<dir>] [suite=<name>] (see docs/subsystems/dino_wm_baseline.md).

Examples::

    # DINO-WM's released Push-T checkpoint, DINO-WM's planning protocol (suite=plan is the default)
    python -m kwm.eval model.checkpoint=checkpoints/pusht/model_latest.pth
    # A model trained here: the run folder's saved config rebuilds it
    python -m kwm.eval run=runs/dino_wm_pusht/20261128_120000
    # The same, with a runtime perf override (no need to touch cfg.model)
    python -m kwm.eval run=runs/dino_wm_pusht/20261128_120000 perf.precision=fp32 perf.attention=explicit

With ``run=...``, the model and data come from that run's ``config.yaml`` and
weights from ``checkpoints/<checkpoint>``; suite, planner and perf still come
from the command line. ``model.*`` and ``data.*`` overrides on the command line
are applied on top of the run's config (``run_overrides`` below), and choosing a
different group (``model=...``, ``data=...``) with ``run=`` is an error. Results
and the full resolved config (including ``model`` and ``data``) are written to
``<results_dir>/<name>_<suite>_<time>/results.json`` and ``config.yaml``,
alongside anything else a suite saves (episodes, videos, plots).

Without ``run=...`` the model is built straight from the ``model`` config
group, which is how DINO-WM's released checkpoint is evaluated
(``model.checkpoint=...`` is loaded inside ``DinoWM.from_config``).
"""

from __future__ import annotations

from datetime import datetime
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import hydra
from hydra.core.hydra_config import HydraConfig
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from kwm.config.schema import register_schemas
from kwm.perf import apply_perf, format_perf, perf_summary_dict, resolve_perf
from kwm.progress import fmt_time, log, stage
from kwm.registry import build_model, get_suite
from kwm.runs import CheckpointState, load_run, save_config
from kwm.train import pick_device, seed_everything

register_schemas()          # before Hydra composes configs/eval.yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent                 # repo root (for configs/ and git metadata)
_CONFIGS_DIR = _REPO_ROOT / "configs"                               # repo configs/ root
_INJECTED_MODEL_OVERRIDE: str | None = None                         # set by _cli_main() when run= supplies the model schema


def _sync(device: torch.device) -> None:
    """Flush queued CUDA kernels before taking a coarse wall-clock timestamp."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _git_info() -> dict[str, Any]:
    """Best-effort git commit, branch, and dirty flag for provenance in ``results.json``."""
    def _run(*args: str) -> str | None:
        try:
            out = subprocess.check_output(
                ["git", *args], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL, text=True, timeout=2.0,
            )
            return out.strip()
        except (OSError, subprocess.SubprocessError):               # git missing, not a repo, or timed out
            return None

    commit = _run("rev-parse", "HEAD")
    branch = _run("rev-parse", "--abbrev-ref", "HEAD")
    status = _run("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": None if status is None else bool(status),
    }


def _system_info(device: torch.device, peak_gpu_memory_mb: float | None = None) -> dict[str, Any]:
    """Hardware and runtime metadata for interpreting timing and reproducibility."""
    is_cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if is_cuda else None
    gpu_mem_gb = round(torch.cuda.get_device_properties(device).total_memory / (1024 ** 3), 2) if is_cuda else None
    return {
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_memory_gb": gpu_mem_gb,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "hostname": socket.gethostname(),
    }


def run_overrides(run: str | None, overrides: Sequence[str]) -> list[str]:
    """The command-line overrides that must be applied on top of a run's saved config.

    With ``run=...`` the model and data come from the run, so Hydra's own
    ``model.*`` and ``data.*`` overrides would land on the defaults and be
    thrown away. This returns them, as ``key=value``, so ``load_run`` can apply
    them to the run's config instead. Swapping a whole group (``model=...``,
    ``data=...``, ``model/...=``) or deleting a key (``~model.x``) cannot be
    applied to a saved run, so it raises. Without a run there is nothing to do.
    """
    if run is None:
        return []
    keep = []
    for o in overrides:
        key = o.split("=", 1)[0]
        bare = key.lstrip("+~")
        if not (bare in ("model", "data") or bare.startswith(("model.", "data.", "model/", "data/"))):
            continue                                           # suite, planner, perf, results_dir, ...: Hydra applies these
        if bare in ("model", "data") or bare.startswith(("model/", "data/")) or key.startswith("~"):
            raise ValueError(f"{o!r}: with run=..., the model and data come from the run's config; "
                             "change single settings instead, e.g. data.root=/mnt/pusht")
        keep.append(o.lstrip("+"))
    return keep


def _cli_run_model_arg(argv: Sequence[str]) -> str | None:
    """Return ``model=<run_model>`` so Hydra validates ``model.*`` overrides against the run's model schema.

    Without this, ``python -m kwm.eval run=runs/kwm_patch_pusht/... model.decoder.n_plan_patches=64``
    fails during Hydra composition because ``configs/eval.yaml`` defaults to
    ``model: dino_wm``. Returns ``None`` when ``run=`` is absent, when the user
    already passed ``model=...`` or ``experiment=...`` (preserving ``run_overrides``'
    group-swap error), or when the run config does not exist yet.
    """
    run_val: str | None = None
    for arg in argv:
        if arg.startswith("-") or "=" not in arg:
            continue
        key, val = arg.split("=", 1)
        bare = key.lstrip("+~")
        if bare in ("model", "experiment") or bare.startswith(("model/", "experiment/")):
            return None                                        # user explicitly chose a model or experiment group
        if bare == "run":
            run_val = val
    if not run_val or run_val.lower() in ("null", "none"):
        return None
    cfg_path = Path(run_val) / "config.yaml"
    if not cfg_path.is_file():
        return None
    saved = OmegaConf.load(cfg_path)
    model_name = saved.get("model", {}).get("name") if isinstance(saved, DictConfig) else None
    if not isinstance(model_name, str) or not model_name.isidentifier():
        return None
    if not (_CONFIGS_DIR / "model" / f"{model_name}.yaml").is_file():
        return None
    return f"model={model_name}"


def evaluate(cfg: DictConfig, overrides: Sequence[str] = (), *, name_overridden: bool = False) -> dict:
    """Build or load the model, run the suite named in ``cfg.suite.name``, save and return its results.

    ``overrides`` are applied on top of a run's saved config (see ``run_overrides``);
    they are ignored without ``run=``, where Hydra has already applied them.
    """
    t_start = time.perf_counter()
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    seed_everything(cfg.seed)                                  # reproducible evaluation
    device = pick_device(cfg.device)                           # cuda if available
    perf = resolve_perf(cfg.perf, device)                      # TF32/bf16 flags, attention, compile, rollout batching
    suite_fn = get_suite(cfg.suite.name)                       # resolve before loading so suites can declare requires_encoder

    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    log(f"[eval] suite {cfg.suite.name}, device {device}{gpu}")
    log(f"[eval] perf: {format_perf(perf, include_eval=True)}")
    t_model = time.perf_counter()
    ckpt_state: CheckpointState | None = None
    if cfg.run is not None:                                    # evaluate a model trained by kwm.train
        effective_overrides = list(overrides)
        has_load_enc = any(o.split("=", 1)[0].lstrip("+~") == "model.load_encoder" for o in effective_overrides)
        # Simulator suites (plan, viz) always feed raw RGB images; turn the frozen encoder back on
        # automatically for cache-trained runs unless the caller explicitly passed model.load_encoder=...
        if getattr(suite_fn, "requires_encoder", False) and not has_load_enc:
            saved_path = Path(cfg.run) / "config.yaml"
            if saved_path.is_file():
                saved_cfg = OmegaConf.load(saved_path)
                if isinstance(saved_cfg, DictConfig) and saved_cfg.get("model", {}).get("load_encoder") is False:
                    effective_overrides.append("model.load_encoder=true")
                    log("[eval] suite requires raw images; enabling model.load_encoder=true for cache-trained run")
        # The saved config and the model with that run's weights
        if effective_overrides:
            log(f"[eval] applying {' '.join(effective_overrides)} on top of the run's config")
        with stage(f"[eval] loading {cfg.run} ({cfg.checkpoint})"):
            run_cfg, model, ckpt_state = load_run(
                cfg.run, cfg.checkpoint, overrides=effective_overrides, return_state=True,
            )
        with open_dict(cfg):                                   # the run decides what the model and its data are
            cfg.model, cfg.data = run_cfg.model, run_cfg.data  # record what was really evaluated
            # Avoid silently labeling a non-default run (e.g. kwm_patch_pusht) as dino_wm_pusht in results/.
            if not name_overridden and cfg.name == "dino_wm_pusht" and run_cfg.get("name"):
                cfg.name = str(run_cfg.name)
    else:
        # From the config, e.g. the released DINO-WM checkpoint
        ckpt = cfg.model.get("checkpoint")
        with stage(f"[eval] building {cfg.model.name}" + (f" from {ckpt}" if ckpt else " (random weights)")):
            model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
    model = model.to(device).eval()                            # evaluation mode: dropout off
    apply_perf(model, perf)                                    # attention backend and torch.compile (after weights load)
    _sync(device)
    model_load_seconds = time.perf_counter() - t_model
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[eval] model: {n_params / 1e6:.1f}M parameters ({n_train / 1e6:.1f}M trainable)")

    # E.g. results/dino_wm_pusht_plan_20261129_150000/: results.json, config.yaml, and any suite files go in here.
    stem = Path(cfg.results_dir) / f"{cfg.name}_{cfg.suite.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    with open_dict(cfg):
        cfg.out_stem = str(stem)
    # Every suite has the signature (whole eval config, model, device) -> dict of results.
    # inference_mode disables both autograd and tensor version/view tracking for lower CPU overhead.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)             # track peak VRAM used by the suite itself
    t_suite = time.perf_counter()
    with torch.inference_mode(), torch.autocast(**perf.amp):   # bf16 on CUDA when enabled, no-op otherwise
        suite_results = suite_fn(cfg, model, device)
    _sync(device)
    suite_seconds = time.perf_counter() - t_suite
    peak_gpu_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None
    total_seconds = time.perf_counter() - t_start

    model_info: dict[str, Any] = {
        "name": str(cfg.model.name),
        "n_params": int(n_params),
        "n_trainable_params": int(n_train),
        "checkpoint_epoch": None if ckpt_state is None else ckpt_state.epoch,
        "checkpoint_step": None if ckpt_state is None else ckpt_state.step,
        "checkpoint_val_loss": None if ckpt_state is None else ckpt_state.val_total_loss,
        "checkpoint_best_val_loss": None if ckpt_state is None else ckpt_state.best_val_loss,
    }
    eval_timing = {
        "total_seconds": total_seconds,
        "model_load_seconds": model_load_seconds,
        "suite_seconds": suite_seconds,
    }
    # Record what was evaluated (hardware, git revision, model stats, perf, timing) next to the suite numbers.
    results = {
        "name": cfg.name,
        "suite": cfg.suite.name,
        "timestamp": timestamp,
        "run": cfg.run,
        "checkpoint": cfg.model.get("checkpoint") if cfg.run is None else cfg.checkpoint,
        "git": _git_info(),
        "system": _system_info(device, peak_gpu_memory_mb=peak_gpu_mb),
        "model": model_info,
        "perf": perf_summary_dict(perf),
        "eval_timing": eval_timing,
        **suite_results,
    }
    save_config(stem, cfg)                                     # full resolved eval, model, data, suite, planner and perf config
    out = stem / "results.json"                                # e.g. results/dino_wm_pusht_plan_20261129_150000/results.json
    out.write_text(json.dumps(results, indent=2))              # human-readable JSON
    log(f"[eval] results written to {out} ({fmt_time(total_seconds)} in all)")
    return results


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    """``python -m kwm.eval``: Hydra builds ``cfg`` from configs/eval.yaml and the command line."""
    # The raw command-line overrides, so model.* / data.* can follow a run= model (see run_overrides).
    task_overrides = list(HydraConfig.get().overrides.task)
    if _INJECTED_MODEL_OVERRIDE is not None and _INJECTED_MODEL_OVERRIDE in task_overrides:
        task_overrides.remove(_INJECTED_MODEL_OVERRIDE)        # strip the internal schema-matching override
    name_overridden = any(o.split("=", 1)[0].lstrip("+~") in ("name", "experiment") for o in task_overrides)
    evaluate(cfg, run_overrides(cfg.run, task_overrides), name_overridden=name_overridden)  # tests call evaluate() directly


def _first_override_index(argv: Sequence[str]) -> int:
    """Index in ``argv`` where Hydra's positional overrides begin (after any leading CLI flags)."""
    from hydra._internal.utils import get_args_parser

    actions = get_args_parser()._option_string_actions
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":                                        # explicit end of options
            return i + 1
        if not tok.startswith("-") or tok == "-":              # first positional override
            return i
        if "=" in tok:                                         # --flag=value occupies a single token
            i += 1
            continue
        action = actions.get(tok)
        step = 1 if (action is None or action.nargs == 0) else 2  # flags with an argument consume the next token too
        i += step
    return len(argv)


def _cli_main() -> None:
    """Inject the saved run's model group for Hydra schema validation before entering ``main()``."""
    global _INJECTED_MODEL_OVERRIDE
    orig_argv = sys.argv
    injected = _cli_run_model_arg(orig_argv[1:])
    _INJECTED_MODEL_OVERRIDE = injected
    if injected is not None:
        args = list(orig_argv[1:])
        idx = _first_override_index(args)                      # keep all Hydra CLI flags ahead of positional overrides
        sys.argv = [orig_argv[0], *args[:idx], injected, *args[idx:]]
    try:
        main()
    finally:
        sys.argv = orig_argv
        _INJECTED_MODEL_OVERRIDE = None


if __name__ == "__main__":  # run as `python -m kwm.eval`
    _cli_main()
