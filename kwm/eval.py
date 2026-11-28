"""Evaluate a trained run, or a pretrained baseline, with a named suite.

    python -m kwm.eval run=runs/kwm_pusht/2026-11-28_12-00-00 suite=diagnostics
    python -m kwm.eval run=runs/kwm_pusht/2026-11-28_12-00-00 suite=plan planner.iters=4
    python -m kwm.eval experiment=dino_wm_pusht suite=plan

With ``run=``, the model and data are rebuilt from that run's own saved config
and checkpoint; the suite and planner come from this command. Without it, the
model is built from the composed experiment (e.g. a baseline that loads its own
released weights). Results go to results/<name>/<date>/<suite>.json.
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from kwm.config import register_configs, validate
from kwm.registry import LOSS_SETS, MODELS, PLANNERS, SUITES, build
from kwm.runs import load_checkpoint, load_config, resolve_device, run_id, seed_everything, write_result

register_configs()


def evaluate(cfg: DictConfig) -> Path:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    if cfg.run is not None:
        run_dir = Path(cfg.run)
        run_cfg = load_config(run_dir)
        model_cfg, data_cfg, loss_cfg = run_cfg.model, run_cfg.data, run_cfg.get("loss")
        rid = run_id(run_dir)
    else:
        run_dir = None
        model_cfg, data_cfg, loss_cfg = cfg.model, cfg.data, cfg.get("loss")
        rid = f"{cfg.name}/pretrained"

    typed = validate(OmegaConf.create({"model": model_cfg, "data": data_cfg, "loss": loss_cfg,
                                       "planner": cfg.planner, "suite": cfg.suite}))
    model = build(MODELS, typed["model"]).to(device)
    if run_dir is not None and load_checkpoint(run_dir, cfg.checkpoint, model, map_location=device) is None:
        raise FileNotFoundError(f"No checkpoint {cfg.checkpoint} in {run_dir}/checkpoints")
    model.eval()
    planner = build(PLANNERS, typed["planner"])
    losses = build(LOSS_SETS, typed["loss"]).to(device) if "loss" in typed else None
    suite = build(SUITES, typed["suite"])

    result = suite.run(model, typed["data"], planner=planner, losses=losses, device=device)
    return write_result(Path(cfg.results_dir), rid, typed["suite"].name, result, cfg)


@hydra.main(config_path="../configs", config_name="eval", version_base="1.3")
def main(cfg: DictConfig) -> None:
    print(evaluate(cfg))


if __name__ == "__main__":
    main()
