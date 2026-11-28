from dataclasses import dataclass

import pytest
from omegaconf import ValidationError

from kwm import registry as R
from kwm.registry import Registry, build


@dataclass
class _Cfg:
    name: str = "thing"
    size: int = 3


def test_register_and_build():
    reg = Registry("test")

    @reg.register("thing", _Cfg)
    class Thing:
        def __init__(self, cfg, extra=0):
            self.cfg, self.extra = cfg, extra

    obj = build(reg, {"name": "thing", "size": 5}, extra=1)
    assert obj.cfg.size == 5 and obj.extra == 1
    assert reg.names() == ["thing"]


def test_unknown_name_lists_known():
    reg = Registry("test")
    reg.register("a", _Cfg)(object)
    with pytest.raises(KeyError, match="Registered: a"):
        reg.get("b")


def test_unknown_key_and_bad_type_fail_fast():
    reg = Registry("test")
    reg.register("thing", _Cfg)(lambda cfg: cfg)
    with pytest.raises(Exception):
        build(reg, {"name": "thing", "sise": 5})
    with pytest.raises(ValidationError):
        build(reg, {"name": "thing", "size": "big"})


def test_duplicate_registration_rejected():
    reg = Registry("test")
    reg.register("thing", _Cfg)(object)
    with pytest.raises(KeyError):
        reg.register("thing", _Cfg)(object)


def test_every_group_has_components():
    import kwm.components  # noqa: F401

    assert {"kwm", "dino_wm"} <= set(R.MODELS.names())
    assert {"simnorm", "layernorm", "sphere", "identity"} <= set(R.NORMS.names())
    assert {"rec", "kl_dyn", "kl_rep", "prop", "var", "roll"} <= set(R.LOSSES.names())
    assert {"cem", "mppi"} <= set(R.PLANNERS.names())
    assert {"diagnostics", "plan"} <= set(R.SUITES.names())
    assert {"synthetic", "pusht_tokens"} <= set(R.DATASETS.names())
