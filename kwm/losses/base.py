"""Loss terms as classes, combined by a weighted set.

The loss config is a dict of terms, each with a ``name`` (which class), a
``weight`` and its own settings:

    loss:
      name: weighted
      terms:
        rec: {name: rec, weight: 1.0}
        dyn: {name: kl_dyn, weight: 0.5, free_bits_per_slot: 0.0625}

so ``loss.terms.dyn.weight=1.0`` changes a weight and ``~loss.terms.rep`` drops
a term, with no code change. A term with weight 0 is skipped entirely.

Models hand the set a dict of records (``decoded``, ``target``, ``pi``, ...);
each term declares which records it needs, and a model that does not produce
them fails with a clear message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from kwm.registry import LOSS_SETS, LOSSES, build
from kwm.types import LossOutput


@dataclass
class LossTermConfig:
    name: str = "???"
    weight: float = 1.0


class LossTerm(nn.Module):
    requires: ClassVar[tuple[str, ...]] = ()

    def __init__(self, cfg: LossTermConfig):
        super().__init__()
        self.cfg = cfg
        self.weight = cfg.weight

    def forward(self, records: dict[str, Any], model=None, batch=None) -> tuple[Tensor, dict[str, float]]:
        """Return the unweighted loss and any metrics worth logging."""
        raise NotImplementedError


@dataclass
class LossSetConfig:
    name: str = "weighted"
    terms: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.terms = {k: LOSSES.parse(v) for k, v in self.terms.items() if v is not None}


@LOSS_SETS.register("weighted", LossSetConfig)
class LossSet(nn.Module):
    def __init__(self, cfg: LossSetConfig):
        super().__init__()
        self.terms = nn.ModuleDict({k: build(LOSSES, v) for k, v in cfg.terms.items()})

    def forward(self, records: dict[str, Any], model=None, batch=None) -> LossOutput:
        total = None
        terms: dict[str, Tensor] = {}
        metrics: dict[str, float] = {}
        for key, term in self.terms.items():
            if term.weight == 0:
                continue
            missing = [r for r in term.requires if r not in records]
            if missing:
                raise KeyError(f"Loss term '{key}' needs records {missing}, which this model does not produce")
            value, extra = term(records, model=model, batch=batch)
            terms[key] = value
            metrics.update({f"{key}/{k}": v for k, v in extra.items()})
            total = term.weight * value if total is None else total + term.weight * value
        if total is None:
            total = torch.zeros(())
        return LossOutput(total=total, terms=terms, metrics=metrics, records=records)
