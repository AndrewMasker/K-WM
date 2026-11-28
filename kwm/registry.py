"""Name-based registries that build each swappable component from its config (see docs/subsystems/README.md).

Every config group entry has a ``name``. Train and eval never branch on that
name; they look it up here. To add a method, write a builder that takes the
group's config dict and returns the component, and register it::

    @register_model("my_model")
    def build(cfg: dict) -> nn.Module: ...

``kwm/components.py`` imports every module that registers something, so
importing it fills the registries.
"""

from __future__ import annotations

from typing import Any, Callable

MODELS: dict[str, Callable[[dict], Any]] = {}
SUITES: dict[str, Callable[..., dict]] = {}


def _register(table: dict, name: str):
    def wrap(fn):
        if name in table:
            raise KeyError(f"{name!r} is already registered")
        table[name] = fn
        return fn

    return wrap


def register_model(name: str):
    return _register(MODELS, name)


def register_suite(name: str):
    return _register(SUITES, name)


def _lookup(table: dict, kind: str, name: str):
    import kwm.components  # noqa: F401  (fills the tables)

    if name not in table:
        raise KeyError(f"no {kind} named {name!r}; registered: {sorted(table)}")
    return table[name]


def build_model(cfg: dict) -> Any:
    """Build the model named by ``cfg["name"]`` (the resolved ``model`` config group)."""
    return _lookup(MODELS, "model", cfg["name"])(cfg)


def get_suite(name: str) -> Callable[..., dict]:
    return _lookup(SUITES, "suite", name)
