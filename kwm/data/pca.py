"""Fixed PCA over cached observation tokens, computed once per dataset."""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def fit_pca(tokens: Tensor, n_components: int) -> dict[str, Tensor]:
    """tokens (N, d) -> {'mean': (d,), 'components': (d, n_components)}, ordered by variance."""
    mean = tokens.mean(0)
    x = tokens - mean
    _, _, v = torch.linalg.svd(x, full_matrices=False)
    return {"mean": mean, "components": v[:n_components].T.contiguous()}


def save_pca(path: str, state: dict[str, Tensor]) -> None:
    torch.save(state, path)
