"""Categorical sample tokens: the uniform mix, the straight-through sample, the KL.

Shapes: probabilities and picks are (B, N_s, n_g, n_c).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as Fn
from torch import Tensor, nn


def probs_from_logits(logits: Tensor, uniform_mix: float) -> Tensor:
    """Softmax per group, mixed with a uniform so no option has zero probability."""
    p = Fn.softmax(logits, dim=-1)
    n_c = logits.shape[-1]
    return (1.0 - uniform_mix) * p + uniform_mix / n_c


def sample_onehot(probs: Tensor, uniform: Optional[Tensor] = None) -> Tensor:
    """One-hot sample per group with a straight-through gradient to ``probs``.

    ``uniform`` holds U(0, 1) draws of the same shape (Gumbel-max). Passing the
    same uniforms gives the same picks for the same probabilities, which is how
    planners share random numbers across candidates.
    """
    if uniform is None:
        uniform = torch.rand_like(probs)
    gumbel = -torch.log(-torch.log(uniform.clamp(1e-10, 1.0 - 1e-7)))
    idx = (probs.clamp_min(1e-12).log() + gumbel).argmax(dim=-1)
    hard = Fn.one_hot(idx, probs.shape[-1]).to(probs.dtype)
    return hard + probs - probs.detach()


def categorical_kl(p: Tensor, q: Tensor) -> Tensor:
    """KL(p || q) per slot, summed over groups: (B, N_s, n_g, n_c) -> (B, N_s)."""
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(dim=(-1, -2))


def entropy(p: Tensor) -> Tensor:
    """Entropy per group: (..., n_c) -> (...)."""
    return -(p * p.clamp_min(1e-12).log()).sum(dim=-1)


class PickEmbedding(nn.Module):
    """s~^j = q^j + sum_g E^g^T s^{j,g}: one learned table of n_c vectors per group."""

    def __init__(self, dim: int, n_groups: int, n_options: int):
        super().__init__()
        self.tables = nn.Parameter(torch.randn(n_groups, n_options, dim) * dim**-0.5)

    def forward(self, slots: Tensor, picks: Tensor) -> Tensor:
        # picks (B, N_s, n_g, n_c) x tables (n_g, n_c, d) -> (B, N_s, d)
        return slots + torch.einsum("bsgc,gcd->bsd", picks, self.tables)
