"""Name-based registries that build each swappable component from its config (models in kwm/components.py, suites in kwm/suites/).

Every config group entry has a ``name``. Train and eval never branch on that
name; they look it up here. To add a method, write a builder that takes the
group's config dict and returns the component, and register it::

    @register_model("my_model")
    def build(cfg: dict) -> nn.Module: ...

``kwm/components.py`` imports every module that registers something, so
importing it fills the registries.

How a decorator registers something: ``register_model("dino_wm")`` returns
the function ``wrap``; Python then calls ``wrap(build)`` on the function
below the decorator, which stores it in ``MODELS["dino_wm"]`` and gives it
back unchanged. Later, ``build_model({"name": "dino_wm", ...})`` looks the
name up and calls the stored builder with the whole config dict.
"""

from __future__ import annotations

import importlib
from typing import Callable , Any

def _load(package: str , name: str , attr: str):
    """Import <package.name> and return <attr>. For example: package = kwm.models , name = dino_wm , attr = build -> return kwm.models.dino_wm.build"""
    if not name.isidentifier():
        raise KeyError(f"name {name!r} is not a valid component name")
    module_name = f"{package}.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name != module_name: # One of the module's imports failed
            raise
        raise KeyError(f"no module named {module_name}") from None
    if not hasattr(module , attr):
        raise KeyError(f"module {module_name} has no attribute {attr}")
    return getattr(module , attr)


def build_model(cfg: dict) -> Any:
    """Build the model named by ``cfg["name"]`` (the resolved ``model`` config group)."""
    return _load("kwm.models", cfg["name"] , "build")(cfg)


def get_suite(name: str) -> Callable[..., dict]:
    """The eval suite registered under ``name`` (``cfg.suite.name``)."""
    return _load("kwm.suites" , name , "run")
