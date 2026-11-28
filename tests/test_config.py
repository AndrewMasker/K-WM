"""Configs compose, carry the docs' defaults, and reject bad keys."""

import pytest

from kwm.config import validate
from tests.conftest import compose_cfg


def test_kwm_pusht_defaults_match_docs():
    cfg = compose_cfg("train", ["experiment=kwm_pusht"])
    t = validate(cfg)
    m, terms, p = t["model"], t["loss"].terms, t["planner"]
    assert (m.n_k, m.n_s, m.n_groups, m.n_options) == (64, 16, 8, 16)
    assert m.norm.name == "simnorm"
    assert terms["dyn"].weight == 0.5 and terms["rep"].weight == 0.1
    assert terms["dyn"].free_bits_per_slot == 0.0625 == terms["rep"].free_bits_per_slot
    assert terms["rec"].weight == terms["prop"].weight == terms["var"].weight == 1.0
    assert (p.candidates, p.elites, p.iters, p.worlds, p.horizon) == (300, 30, 30, 4, 5)
    assert p.cost.n_patches == 64
    assert m.modalities["image"].n_tokens == 256 and m.modalities["image"].dim == 384


def test_dino_wm_experiment_composes():
    cfg = compose_cfg("train", ["experiment=dino_wm_pusht"])
    t = validate(cfg)
    assert t["model"].name == "dino_wm"
    assert t["planner"].cost.n_patches is None and t["planner"].cost.proprio_weight == 1.0
    assert t["loss"].terms == {}


@pytest.mark.parametrize("norm", ["simnorm", "layernorm", "sphere", "identity"])
def test_norm_group_override(norm):
    t = validate(compose_cfg("train", ["experiment=debug", f"norm={norm}"]))
    assert t["model"].norm.name == norm


def test_ablation_is_one_override_line():
    t = validate(compose_cfg("train", ["experiment=kwm_pusht", "model.n_k=256", "model.n_s=32",
                                       "loss.terms.dyn.weight=1.0", "~loss.terms.rep"]))
    assert t["model"].n_k == 256 and t["model"].n_s == 32
    assert t["loss"].terms["dyn"].weight == 1.0 and "rep" not in t["loss"].terms


def test_eval_planner_override():
    cfg = compose_cfg("eval", ["experiment=kwm_pusht", "suite=plan", "planner.iters=4"])
    t = validate(cfg)
    assert t["planner"].iters == 4 and t["suite"].max_replans == 4 and t["suite"].n_goals == 50


def test_typo_in_top_level_rejected_by_hydra():
    with pytest.raises(Exception, match="stepz"):
        compose_cfg("train", ["experiment=debug", "train.stepz=1"])


def test_appended_typo_rejected_by_schema():
    cfg = compose_cfg("train", ["experiment=debug", "+model.n_kk=3"])
    with pytest.raises(Exception, match="n_kk"):
        validate(cfg)


def test_bad_norm_key_rejected():
    cfg = compose_cfg("train", ["experiment=debug", "norm=sphere", "+model.norm.group_size=8"])
    with pytest.raises(Exception, match="group_size"):
        validate(cfg)


def test_unknown_component_rejected():
    cfg = compose_cfg("train", ["experiment=debug", "loss.terms.rec.name=recc"])
    with pytest.raises(KeyError, match="recc"):
        validate(cfg)
