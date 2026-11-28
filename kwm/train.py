"""Train any WorldModel from a composed config.

    python -m kwm.train experiment=kwm_pusht
    python -m kwm.train experiment=kwm_pusht norm=layernorm model.n_k=256
    python -m kwm.train -m experiment=kwm_pusht model.n_k=16,64,256 seed=0,1,2

The script never names a method: the model, data, loss terms and norm are all
built from the config through the registries.
"""

from __future__ import annotations

import time
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from kwm import diagnostics
from kwm.config import register_configs, validate
from kwm.data.datasets import build_loader
from kwm.registry import LOSS_SETS, MODELS, build
from kwm.runs import MetricsLog, resolve_device, save_checkpoint, save_config, seed_everything

register_configs()


def train(cfg: DictConfig, run_dir: Path) -> Path:
    typed = validate(cfg)                     # fail fast on any bad key before building
    seed_everything(cfg.seed)
    device = resolve_device(cfg.train.device)
    save_config(run_dir, cfg)

    model = build(MODELS, typed["model"]).to(device)
    losses = build(LOSS_SETS, typed["loss"]).to(device)
    t = cfg.train
    loader = build_loader(typed["data"], "train", t.window, t.batch_size, t.num_workers)
    opt = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    log = MetricsLog(run_dir / "metrics.jsonl")

    step, start = 0, time.time()
    model.train()
    while step < t.steps:
        for batch in loader:
            batch = batch.to(device)
            out = model.loss(batch, losses)
            opt.zero_grad(set_to_none=True)
            out.total.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
            opt.step()
            step += 1
            if step % t.log_every == 0 or step == t.steps:
                values = {"loss/total": out.total.item(), "grad_norm": gnorm.item(),
                          "time": time.time() - start}
                values.update({f"loss/{k}": v.item() for k, v in out.terms.items()})
                values.update(out.metrics)
                values.update(diagnostics.cheap(out.records))
                log.write(step, values)
            if step % t.ckpt_every == 0:
                save_checkpoint(run_dir, f"step_{step}.pt", model, opt, step)
            if step >= t.steps:
                break
    save_checkpoint(run_dir, "last.pt", model, opt, step)
    return run_dir


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
