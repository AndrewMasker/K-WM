"""Name-based registries that build each swappable component from its config (see docs/subsystems/README.md).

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

For K-WM: register the K-WM builder in kwm/components.py under ``kwm``,
the ``name`` in configs/model/kwm.yaml. Losses, norms and planners can get
their own tables here the same way, so that train and eval never branch on
a component's name.
"""

from __future__ import annotations

from typing import Any, Callable

# name -> builder(cfg dict) -> model
MODELS: dict[str, Callable[[dict], Any]] = {}
# name -> suite(eval cfg, model, device) -> results dict
SUITES: dict[str, Callable[..., dict]] = {}


def _register(table: dict, name: str):
    """A decorator that stores the decorated function in ``table[name]``; registering a name twice is an error."""
    def wrap(fn):
        """Store ``fn`` under ``name`` and hand it back unchanged, so the decorated name still works."""
        if name in table:  # two components claiming one name is a bug
            raise KeyError(f"{name!r} is already registered")
        table[name] = fn   # store the builder
        return fn

    return wrap


def register_model(name: str):
    """Decorator: ``@register_model("name")`` above a builder ``fn(cfg: dict) -> model``."""
    return _register(MODELS, name)


def register_suite(name: str):
    """Decorator: ``@register_suite("name")`` above ``fn(cfg, model, device) -> dict``."""
    return _register(SUITES, name)


def _lookup(table: dict, kind: str, name: str):
    """``table[name]``, after making sure every registering module has been imported."""
    import kwm.components  # noqa: F401  (fills the tables)

    if name not in table:  # unknown name: list the valid ones in the error
        raise KeyError(f"no {kind} named {name!r}; registered: {sorted(table)}")
    return table[name]


def build_model(cfg: dict) -> Any:
    """Build the model named by ``cfg["name"]`` (the resolved ``model`` config group)."""
    return _lookup(MODELS, "model", cfg["name"])(cfg)


def get_suite(name: str) -> Callable[..., dict]:
    """The eval suite registered under ``name`` (``cfg.suite.name``)."""
    return _lookup(SUITES, "suite", name)
