"""Diagnostics from docs/subsystems/diagnostics.md, written against the WorldModel interface.

``cheap`` runs on the records of every training step; the rest are run by the
``diagnostics`` eval suite.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
from torch import Tensor

from kwm.modules.sampling import categorical_kl, entropy
from kwm.types import Batch, Belief


def _stack(x: Any) -> Tensor:
    """Records are (B, T, ...) tensors, or per-step lists when the first step drew more slots."""
    if isinstance(x, Tensor):
        return x
    keep = [v for v in x if v.shape == x[-1].shape]
    return torch.stack(keep, dim=1)


def effective_rank(k: Tensor) -> float:
    """RankMe: exp of the entropy of the normalized singular values of (samples, d)."""
    s = torch.linalg.svdvals(k.reshape(-1, k.shape[-1]).float())
    p = s / s.sum().clamp_min(1e-12)
    return math.exp(-(p * p.clamp_min(1e-12).log()).sum().item())


def option_usage(pi: Tensor, threshold: float = 0.05) -> float:
    """Mean number of options per group used across the batch (mean prob above threshold)."""
    used = pi.reshape(-1, *pi.shape[-2:]).mean(0) > threshold          # (n_g, n_c) per slot-flattened
    return used.float().sum(-1).mean().item()


def active_slots(pi: Tensor, pi_hat: Tensor, kl_threshold: float = 0.05) -> float:
    """Share of slots whose pi differs from pi_hat by more than the threshold (nats)."""
    return (categorical_kl(pi, pi_hat) > kl_threshold).float().mean().item()


def slot_duplication(pi: Tensor) -> float:
    """Mean max cosine similarity between different slots' probabilities, (B, N_s, n_g, n_c)."""
    v = torch.nn.functional.normalize(pi.flatten(2), dim=-1)
    sim = v @ v.transpose(1, 2)
    sim = sim - 2 * torch.eye(sim.shape[-1], device=sim.device)
    return sim.max(-1).values.mean().item()


def readout_entropy(attn: Tensor) -> float:
    """Mean entropy of R's attention rows, against log(# observation tokens)."""
    return entropy(attn).mean().item() / math.log(attn.shape[-1])


@torch.no_grad()
def cheap(records: dict[str, Any]) -> dict[str, float]:
    """Metrics cheap enough to log every step."""
    out: dict[str, float] = {}
    if "k" in records:
        k = _stack(records["k"])
        out["k/effective_rank"] = effective_rank(k[:, -1])
        out["k/std"] = k.std(0).mean().item()
        out["k/norm"] = k.norm(dim=-1).mean().item()
    if "pi" in records and "pi_hat" in records:
        pi, pi_hat = _stack(records["pi"]), _stack(records["pi_hat"])
        out["samples/option_usage"] = option_usage(pi)
        out["samples/active_slots"] = active_slots(pi, pi_hat)
        out["samples/slot_duplication"] = slot_duplication(pi[:, -1])
        out["samples/entropy_pi"] = entropy(pi).mean().item()
        out["samples/entropy_pi_hat"] = entropy(pi_hat).mean().item()
    if "readout_attn" in records:
        out["readout/entropy_frac"] = readout_entropy(_stack(records["readout_attn"]))
    return out


@torch.no_grad()
def rollout_error(model, batch: Batch, horizon: int, n_samples: int = 4) -> dict[str, list[float]]:
    """Open-loop decoder error against horizon from the belief after O_0, best and mean over samples."""
    horizon = min(horizon, batch.window)
    belief = model.init_belief(batch.obs_at(0)).repeat(n_samples)
    actions = batch.actions[:, :horizon].repeat(n_samples, 1, 1, 1)
    beliefs = model.imagine(belief, actions)
    best, mean, copy_last = [], [], []
    last_target = model.target(batch.obs_at(0))
    for h, b in enumerate(beliefs, start=1):
        target = model.target(batch.obs_at(h))
        err = (model.decode(b) - target.repeat(n_samples, 1, 1)).pow(2).mean((1, 2))
        err = err.view(n_samples, -1)
        best.append(err.min(0).values.mean().item())
        mean.append(err.mean().item())
        copy_last.append((last_target - target).pow(2).mean().item())
    return {"best": best, "mean": mean, "baseline_copy_last": copy_last}


@torch.no_grad()
def fold_sensitivity(model, belief: Belief, n: int = 4) -> Optional[float]:
    """Fold one belief with n different samples and measure how much the decodes differ.

    Near zero means F ignores its samples, so imagined rollouts stop branching.
    """
    if belief.pi is None:
        return None
    decodes = torch.stack([model.decode(model.resample(belief)) for _ in range(n)])
    return decodes.std(0).mean().item()
