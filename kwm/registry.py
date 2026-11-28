"""Name-based registries with typed config schemas.

Every swappable component registers itself under a short name together with a
dataclass schema. A config node such as ``{name: simnorm, groups: 8}`` is built
with :func:`build`, which looks up the name, merges the node into the schema and
fails fast on an unknown name, an unknown key or a wrongly typed value.

    @NORMS.register("simnorm", SimNormConfig)
    class SimNorm(nn.Module):
        def __init__(self, cfg: SimNormConfig, dim: int): ...

    norm = build(NORMS, cfg.model.norm, dim=256)
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Generic, TypeVar

from omegaconf import DictConfig, OmegaConf

T = TypeVar("T")


@dataclasses.dataclass
class Entry(Generic[T]):
    name: str
    cls: Callable[..., T]
    schema: type


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, Entry[T]] = {}

    def register(self, name: str, schema: type) -> Callable[[Callable[..., T]], Callable[..., T]]:
        if not dataclasses.is_dataclass(schema):
            raise TypeError(f"{self.kind} '{name}': schema must be a dataclass, got {schema!r}")

        def deco(cls: Callable[..., T]) -> Callable[..., T]:
            if name in self._entries:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._entries[name] = Entry(name, cls, schema)
            return cls

        return deco

    def get(self, name: str) -> Entry[T]:
        if name not in self._entries:
            known = ", ".join(sorted(self._entries)) or "none"
            raise KeyError(f"Unknown {self.kind} '{name}'. Registered: {known}")
        return self._entries[name]

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def parse(self, cfg: Any) -> Any:
        """Validate a config node against its schema and return the typed dataclass."""
        node = _as_dictconfig(cfg)
        if "name" not in node:
            raise KeyError(f"{self.kind} config has no 'name' key: {OmegaConf.to_yaml(node)}")
        entry = self.get(node.name)
        merged = OmegaConf.merge(OmegaConf.structured(entry.schema), node)
        return OmegaConf.to_object(merged)


def _as_dictconfig(cfg: Any) -> DictConfig:
    if isinstance(cfg, DictConfig):
        # Resolve interpolations such as ${data.modalities} against the full config
        # before the node is detached from it.
        return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if dataclasses.is_dataclass(cfg):
        return OmegaConf.structured(cfg)
    return OmegaConf.create(cfg)


def build(registry: Registry[T], cfg: Any, **kwargs: Any) -> T:
    """Build the component named by ``cfg.name``; extra kwargs go to the constructor."""
    typed = cfg if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type) else registry.parse(cfg)
    return registry.get(typed.name).cls(typed, **kwargs)


# One registry per config group. Components register themselves on import;
# ``kwm.components`` imports every module so the registries are full.
MODELS: Registry = Registry("model")
NORMS: Registry = Registry("norm")
LOSSES: Registry = Registry("loss term")
LOSS_SETS: Registry = Registry("loss set")
PLANNERS: Registry = Registry("planner")
COSTS: Registry = Registry("planning cost")
DATASETS: Registry = Registry("dataset")
ENCODERS: Registry = Registry("encoder")
ENVS: Registry = Registry("environment")
SUITES: Registry = Registry("eval suite")
