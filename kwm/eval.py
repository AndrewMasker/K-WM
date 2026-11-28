"""Evaluation entry point: python -m kwm.eval run=<dir> suite=<name> (see docs/subsystems/diagnostics.md and docs/subsystems/planning.md).

Examples::

    # DINO-WM's released Push-T checkpoint, DINO-WM's planning protocol
    python -m kwm.eval experiment=dino_wm_pusht suite=plan model.checkpoint=checkpoints/pusht/model_latest.pth
    # A model trained here: the run folder's saved config rebuilds it
    python -m kwm.eval run=runs/dino_wm_pusht/20261128_120000 suite=plan planner=dino_wm_cem

With ``run=...``, the model and data come from that run's ``config.yaml`` and
weights from ``checkpoints/<checkpoint>``; suite and planner still come from
the command line. Results are written to ``<results_dir>/<name>_<suite>_<time>.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

from kwm.config.schema import register_schemas
from kwm.registry import build_model, get_suite
from kwm.runs import load_run
from kwm.train import pick_device, seed_everything

register_schemas()


def evaluate(cfg: DictConfig) -> dict:
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    if cfg.run is not None:
        run_cfg, model = load_run(cfg.run, cfg.checkpoint)
        with open_dict(cfg):  # the run decides what the model and its data are
            cfg.model, cfg.data = run_cfg.model, run_cfg.data
    else:
        model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
    model = model.to(device).eval()

    results = get_suite(cfg.suite.name)(cfg, model, device)
    results = {"name": cfg.name, "suite": cfg.suite.name, "run": cfg.run,
               "checkpoint": cfg.model.get("checkpoint") if cfg.run is None else cfg.checkpoint, **results}
    out = Path(cfg.results_dir) / f"{cfg.name}_{cfg.suite.name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"results written to {out}")
    return results


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
