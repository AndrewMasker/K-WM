"""Containers passed across the WorldModel interface.

Shapes are per batch: B is the batch size, T the window length. Observations are
a dict from modality name to tokens, so more modalities need no new signature.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from torch import Tensor

Obs = dict[str, Tensor]  # modality -> (B, N_m, d_m) frozen-encoder tokens


def _map_tensors(obj, fn: Callable[[Tensor], Tensor]):
    """Apply ``fn`` to every tensor field of a dataclass, keeping None and dicts of tensors."""
    changes = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, Tensor):
            changes[f.name] = fn(v)
        elif isinstance(v, dict) and v and all(isinstance(x, Tensor) for x in v.values()):
            changes[f.name] = {k: fn(x) for k, x in v.items()}
    return dataclasses.replace(obj, **changes)


@dataclass
class Belief:
    """What a world model carries from step to step.

    ``k`` is the one world the loop carries forward and the only field every
    model must fill. K-WM also keeps the prediction, the slots and both sets of
    probabilities, so it can draw other worlds from the same belief
    (docs/subsystems/knowledge_state.md). A baseline such as DINO-WM leaves them None.
    """

    k: Tensor                         # (B, N_k, d) the current world
    k_hat: Optional[Tensor] = None    # (B, N_k, d) P's prediction before the fold
    slots: Optional[Tensor] = None    # (B, N_s, d) Q for this step
    pi: Optional[Tensor] = None       # (B, N_s, n_g, n_c) C's probabilities (pi_hat when imagined)
    pi_hat: Optional[Tensor] = None   # (B, N_s, n_g, n_c) P's probabilities
    extras: dict[str, Tensor] = field(default_factory=dict)  # model-specific, e.g. frame history

    @property
    def batch_size(self) -> int:
        return self.k.shape[0]

    def map(self, fn: Callable[[Tensor], Tensor]) -> "Belief":
        return _map_tensors(self, fn)

    def repeat(self, n: int) -> "Belief":
        """Tile the batch n times: index c * B + b holds copy c of element b."""
        return self.map(lambda x: x.repeat(n, *([1] * (x.dim() - 1))))

    def index(self, idx) -> "Belief":
        return self.map(lambda x: x[idx])

    def detach(self) -> "Belief":
        return self.map(Tensor.detach)


@dataclass
class StepNoise:
    """Random numbers for one step, passed explicitly so planners can share them.

    Sharing one StepNoise across every candidate gives common random numbers
    (docs/subsystems/planning.md). Models that need no noise return None.
    """

    eps: Optional[Tensor] = None      # (B, N_s, d) slot noise
    uniform: Optional[Tensor] = None  # (B, N_s, n_g, n_c) uniforms for the categorical sample

    def map(self, fn: Callable[[Tensor], Tensor]) -> "StepNoise":
        return _map_tensors(self, fn)

    def repeat(self, n: int) -> "StepNoise":
        return self.map(lambda x: x.repeat(n, *([1] * (x.dim() - 1))))


@dataclass
class Batch:
    """A training window of T steps: T + 1 observations and T action chunks."""

    obs: Obs                          # modality -> (B, T + 1, N_m, d_m)
    actions: Tensor                   # (B, T, chunk, d_a)
    proprio: Optional[Tensor] = None  # (B, T + 1, p) measured agent state
    state: Optional[Tensor] = None    # (B, T + 1, s) full simulator state, for probes

    @property
    def batch_size(self) -> int:
        return self.actions.shape[0]

    @property
    def window(self) -> int:
        return self.actions.shape[1]

    def obs_at(self, t: int) -> Obs:
        return {m: x[:, t] for m, x in self.obs.items()}

    def to(self, device) -> "Batch":
        return _map_tensors(self, lambda x: x.to(device))

    @staticmethod
    def collate(items: list[dict]) -> "Batch":
        obs = {m: torch.stack([it["obs"][m] for it in items]) for m in items[0]["obs"]}
        stack = lambda key: torch.stack([it[key] for it in items]) if items[0].get(key) is not None else None
        return Batch(obs=obs, actions=stack("actions"), proprio=stack("proprio"), state=stack("state"))


@dataclass
class LossOutput:
    """Weighted total plus every term, unweighted, for logging."""

    total: Tensor
    terms: dict[str, Tensor]
    metrics: dict[str, float] = field(default_factory=dict)
    records: dict = field(default_factory=dict)   # what the terms were computed from, for diagnostics
