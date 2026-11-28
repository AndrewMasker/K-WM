"""Run and result directories.

    runs/<name>/<date>/config.yaml          resolved config, enough to rebuild everything
    runs/<name>/<date>/checkpoints/last.pt  model and optimizer state
    runs/<name>/<date>/metrics.jsonl        one line per logged step
    results/<name>/<date>/<suite>.json      written by kwm.eval
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

CONFIG_FILE = "config.yaml"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_config(run_dir: Path, cfg: DictConfig) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / CONFIG_FILE, resolve=True)


def load_config(run_dir: Path) -> DictConfig:
    path = Path(run_dir) / CONFIG_FILE
    if not path.exists():
        raise FileNotFoundError(f"No {CONFIG_FILE} in {run_dir}; is it a kwm.train run directory?")
    return OmegaConf.load(path)


def save_checkpoint(run_dir: Path, name: str, model, optimizer=None, step: int = 0) -> Path:
    path = Path(run_dir) / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "step": step}, path)
    return path


def load_checkpoint(run_dir: Path, name: str, model, map_location="cpu") -> Optional[int]:
    path = Path(run_dir) / "checkpoints" / name
    if not path.exists():
        return None
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state["model"])
    return state.get("step", 0)


class MetricsLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, step: int, values: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"step": step, **values}) + "\n")


def run_id(run_dir: Path) -> str:
    """runs/<name>/<date> -> <name>/<date>, used to place results."""
    p = Path(run_dir).resolve()
    return f"{p.parent.name}/{p.name}"


def write_result(results_dir: Path, run: str, suite: str, result: dict[str, Any], cfg: DictConfig) -> Path:
    out = Path(results_dir) / run / f"{suite}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"run": run, "suite": suite, "config": OmegaConf.to_container(cfg, resolve=True), "result": result}
    out.write_text(json.dumps(payload, indent=2))
    return out
