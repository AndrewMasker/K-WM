"""Find a model or an eval suite from its config ``name``: the name is the module's name.

Train and eval never branch on a component's name. They hand it to this
module, which imports the module of that name and returns one function from
it. There is no table to register in: the folder layout is the registry::

    model.name: dino_wm   ->  kwm/models/dino_wm/   build(cfg) -> model
    suite.name: plan      ->  kwm/suites/plan.py    run(cfg, model, device) -> results dict
    suite.name: viz       ->  kwm/suites/viz.py     run(cfg, model, device) -> results dict

To add a model, add a package under kwm/models/ whose ``__init__.py``
exports ``build``; to add a suite, add a module under kwm/suites/ that
defines ``run``. Nothing else has to change.

Only the module that is asked for gets imported, so naming a model does not
pull in the code (or torch.hub) of the others, and a half-written model
cannot break the ones that work.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable


def _load(package: str, name: str, attr: str) -> Any:
    """``package.name``'s ``attr``, e.g. ("kwm.models", "dino_wm", "build") -> kwm.models.dino_wm.build.

    Raises ``KeyError`` when ``name`` is not a plain identifier, when there
    is no module ``package.name``, or when that module has no ``attr``. An
    import error from *inside* the module (a missing dependency, a typo in
    one of its imports) is raised as it is, so it is not mistaken for a
    missing component.
    """
    if not name.isidentifier():                     # "dino_wm.model" or "../x" must not reach other modules
        raise KeyError(f"{name!r} is not a valid component name (letters, digits and _ only)")
    module_name = f"{package}.{name}"               # e.g. kwm.models.dino_wm
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name != module_name:                   # the module exists but one of its own imports failed
            raise
        raise KeyError(f"no {module_name}: is there a {module_name.replace('.', '/')} module or package?") from None
    if not hasattr(module, attr):                   # the module exists but does not follow the convention
        raise KeyError(f"{module_name} has no {attr}()")
    return getattr(module, attr)


def build_model(cfg: dict) -> Any:
    """Build the model named by ``cfg["name"]`` (the resolved ``model`` config group) with its ``build(cfg)``."""
    return _load("kwm.models", cfg["name"], "build")(cfg)


def get_suite(name: str) -> Callable[..., dict]:
    """The ``run(cfg, model, device)`` of the eval suite named ``name`` (``cfg.suite.name``)."""
    return _load("kwm.suites", name, "run")
