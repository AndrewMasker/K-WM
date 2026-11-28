"""The terms of the objective (docs/subsystems/training.md)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as Fn
from torch import Tensor

from kwm.losses.base import LossTerm, LossTermConfig
from kwm.modules.sampling import categorical_kl
from kwm.registry import LOSSES


def _steps(x: Any) -> list[Tensor]:
    """Records are (B, T, ...) tensors, or per-step lists when step shapes differ."""
    return list(x) if isinstance(x, (list, tuple)) else list(x.unbind(1))


# ---- L_rec ------------------------------------------------------------------
@dataclass
class RecConfig(LossTermConfig):
    name: str = "rec"


@LOSSES.register("rec", RecConfig)
class RecLoss(LossTerm):
    """MSE of D(K_{t+1}) against the fixed, stop-gradient target of O_{t+1}. The main collapse guard."""

    requires = ("decoded", "target")

    def forward(self, records, model=None, batch=None):
        loss = Fn.mse_loss(records["decoded"], records["target"].detach())
        return loss, {}


# ---- L_dyn and L_rep ----------------------------------------------------------
@dataclass
class KLConfig(LossTermConfig):
    free_bits_per_slot: float = 0.0625   # nats; 1 nat per step at N_s = 16, as in DreamerV3
    kl_uniform_mix: float = 0.0          # open question: re-apply the 1% mix inside the KL


class _KLTerm(LossTerm):
    """KL(pi || pi_hat) per slot, summed over groups, clipped below the per-slot free-bits floor."""

    requires = ("pi", "pi_hat")
    stop_grad_on: str = ""

    def _mix(self, p: Tensor) -> Tensor:
        m = self.cfg.kl_uniform_mix
        return p if m == 0 else (1 - m) * p + m / p.shape[-1]

    def forward(self, records, model=None, batch=None):
        losses, raw = [], []
        for pi, pi_hat in zip(_steps(records["pi"]), _steps(records["pi_hat"])):
            if self.stop_grad_on == "pi":
                pi = pi.detach()
            else:
                pi_hat = pi_hat.detach()
            kl = categorical_kl(self._mix(pi), self._mix(pi_hat))         # (B, N_s)
            raw.append(kl.sum(-1).mean())
            losses.append(kl.clamp_min(self.cfg.free_bits_per_slot).sum(-1).mean())
        return torch.stack(losses).mean(), {"kl_raw": torch.stack(raw).mean().item()}


@dataclass
class DynConfig(KLConfig):
    name: str = "kl_dyn"
    weight: float = 0.5


@LOSSES.register("kl_dyn", DynConfig)
class DynLoss(_KLTerm):
    """Trains P: KL(sg(pi) || pi_hat)."""

    stop_grad_on = "pi"


@dataclass
class RepConfig(KLConfig):
    name: str = "kl_rep"
    weight: float = 0.1


@LOSSES.register("kl_rep", RepConfig)
class RepLoss(_KLTerm):
    """Prices C: KL(pi || sg(pi_hat))."""

    stop_grad_on = "pi_hat"


# ---- L_prop -------------------------------------------------------------------
@dataclass
class PropConfig(LossTermConfig):
    name: str = "prop"
    scale: float = 1.0                   # divides the agent state before the MSE


@LOSSES.register("prop", PropConfig)
class PropLoss(LossTerm):
    requires = ("proprio_pred", "proprio_target")

    def forward(self, records, model=None, batch=None):
        s = self.cfg.scale
        return Fn.mse_loss(records["proprio_pred"] / s, records["proprio_target"] / s), {}


# ---- L_var --------------------------------------------------------------------
@dataclass
class VarConfig(LossTermConfig):
    name: str = "var"
    threshold: float = 0.1               # tau; must match the token normalization
    on: tuple[str, ...] = ("z", "k")


@LOSSES.register("var", VarConfig)
class VarLoss(LossTerm):
    """mean relu(tau - std) per dimension, per token, across the batch."""

    requires = ()

    def forward(self, records, model=None, batch=None):
        parts, metrics = [], {}
        for key in self.cfg.on:
            x = records[key]
            x = torch.stack(x, 1) if isinstance(x, list) else x     # (B, T, N, d)
            std = x.std(dim=0)                                       # across the batch, per token
            parts.append(Fn.relu(self.cfg.threshold - std).mean())
            metrics[f"std_{key}"] = std.mean().item()
        return torch.stack(parts).sum(), metrics


# ---- L_roll -------------------------------------------------------------------
@dataclass
class RollConfig(LossTermConfig):
    name: str = "roll"
    weight: float = 0.0                  # lambda_roll is set per run
    n_rollouts: int = 4
    horizon: int = 4
    every: int = 4


@LOSSES.register("roll", RollConfig)
class RollLoss(LossTerm):
    """Best-of-N open-loop decoder loss (docs/subsystems/training.md, L_roll details)."""

    requires = ("k",)

    def forward(self, records, model=None, batch=None):
        raise NotImplementedError(
            "L_roll is not written yet: imagine N rollouts from the same belief with model.imagine, "
            "decode along the horizon and backprop only the closest. Keep its weight at 0 until then."
        )
