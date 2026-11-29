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
different group (``model=...``, ``data=...``) with ``run=`` is an error. Results are written to ``<results_dir>/<name>_<suite>_<time>.json``,
and anything else a suite saves (episodes, videos) to the folder of the same name.

Without ``run=...`` the model is built straight from the ``model`` config
group, which is how DINO-WM's released checkpoint is evaluated
(``model.checkpoint=...`` is loaded inside ``DinoWM.from_config``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import hydra
from hydra.core.hydra_config import HydraConfig
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from kwm.config.schema import register_schemas
from kwm.perf import apply_perf, format_perf, perf_summary_dict, resolve_perf
from kwm.progress import fmt_time, log, stage
from kwm.registry import build_model, get_suite
from kwm.runs import load_run
from kwm.train import pick_device, seed_everything

register_schemas()          # before Hydra composes configs/eval.yaml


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


def evaluate(cfg: DictConfig, overrides: Sequence[str] = ()) -> dict:
    """Build or load the model, run the suite named in ``cfg.suite.name``, save and return its results.

    ``overrides`` are applied on top of a run's saved config (see ``run_overrides``);
    they are ignored without ``run=``, where Hydra has already applied them.
    """
    t_start = time.time()
    seed_everything(cfg.seed)                                  # reproducible evaluation
    device = pick_device(cfg.device)                           # cuda if available
    perf = resolve_perf(cfg.perf, device)                      # TF32/bf16 flags, attention, compile, rollout batching

    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    log(f"[eval] suite {cfg.suite.name}, device {device}{gpu}")
    log(f"[eval] perf: {format_perf(perf, include_eval=True)}")
    if cfg.run is not None:                                    # evaluate a model trained by kwm.train
        # The saved config and the model with that run's weights
        if overrides:
            log(f"[eval] applying {' '.join(overrides)} on top of the run's config")
        with stage(f"[eval] loading {cfg.run} ({cfg.checkpoint})"):
            run_cfg, model = load_run(cfg.run, cfg.checkpoint, overrides=overrides)
        with open_dict(cfg):                                   # the run decides what the model and its data are
            cfg.model, cfg.data = run_cfg.model, run_cfg.data  # record what was really evaluated
    else:
        # From the config, e.g. the released DINO-WM checkpoint
        ckpt = cfg.model.get("checkpoint")
        with stage(f"[eval] building {cfg.model.name}" + (f" from {ckpt}" if ckpt else " (random weights)")):
            model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
    model = model.to(device).eval()                            # evaluation mode: dropout off
    apply_perf(model, perf)                                    # attention backend and torch.compile (after weights load)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[eval] model: {n_params / 1e6:.1f}M parameters ({n_train / 1e6:.1f}M trainable)")

    # E.g. results/dino_wm_pusht_plan_20261129_150000: the JSON is this + .json,
    # and suites that save more (episodes, videos) put it in this folder.
    stem = Path(cfg.results_dir) / f"{cfg.name}_{cfg.suite.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    with open_dict(cfg):
        cfg.out_stem = str(stem)
    # Every suite has the signature (whole eval config, model, device) -> dict of results.
    # inference_mode disables both autograd and tensor version/view tracking for lower CPU overhead.
    with torch.inference_mode(), torch.autocast(**perf.amp):   # bf16 on CUDA when enabled, no-op otherwise
        results = get_suite(cfg.suite.name)(cfg, model, device)
    # Record what was evaluated (and which perf settings ran) next to the numbers.
    results = {"name": cfg.name, "suite": cfg.suite.name, "run": cfg.run,
               "checkpoint": cfg.model.get("checkpoint") if cfg.run is None else cfg.checkpoint,
               "perf": perf_summary_dict(perf), **results}
    out = stem.with_name(stem.name + ".json")                  # e.g. results/dino_wm_pusht_plan_20261129_150000.json
    out.parent.mkdir(parents=True, exist_ok=True)              # make results/ if needed
    out.write_text(json.dumps(results, indent=2))              # human-readable JSON
    log(f"[eval] results written to {out} ({fmt_time(time.time() - t_start)} in all)")
    return results


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    """``python -m kwm.eval``: Hydra builds ``cfg`` from configs/eval.yaml and the command line."""
    # The raw command-line overrides, so model.* / data.* can follow a run= model (see run_overrides).
    task_overrides = list(HydraConfig.get().overrides.task)
    evaluate(cfg, run_overrides(cfg.run, task_overrides))  # tests call evaluate() directly


if __name__ == "__main__":  # run as `python -m kwm.eval`
    main()
