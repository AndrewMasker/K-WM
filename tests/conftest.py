from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

import kwm.components  # noqa: F401
from kwm.config import register_configs, validate
from kwm.data.datasets import build_loader
from kwm.registry import LOSS_SETS, MODELS, build

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
register_configs()


def compose_cfg(config_name: str = "train", overrides: list[str] | None = None):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose(config_name=config_name, overrides=overrides or [])


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture
def debug_cfg():
    return compose_cfg("train", ["experiment=debug"])


@pytest.fixture
def typed(debug_cfg):
    return validate(debug_cfg)


@pytest.fixture
def model(typed):
    return build(MODELS, typed["model"])


@pytest.fixture
def losses(typed):
    return build(LOSS_SETS, typed["loss"])


@pytest.fixture
def batch(typed, debug_cfg):
    loader = build_loader(typed["data"], "train", debug_cfg.train.window, debug_cfg.train.batch_size)
    return next(iter(loader))
