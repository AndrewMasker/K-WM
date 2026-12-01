"""Tests for deterministic K-WM's norms, embeddings and predictor (kwm/models/kwm_det).

Everything runs offline on CPU with tiny dimensions so no DINOv2 weights are
downloaded.
"""

from __future__ import annotations

import math

import pytest
import torch

from kwm.models.kwm_det.config import KWMDetConfig
from kwm.models.kwm_det.embeddings import Vec2TokensEmbedding
from kwm.models.kwm_det.model import KWMDet
from kwm.models.kwm_det.norms import K_NORMS, make_K_norm
from kwm.models.kwm_det.predictor import Predictor


# -------------------------------------------------------------------- norms


@pytest.mark.parametrize("name", K_NORMS)
def test_k_norms_are_idempotent_and_have_expected_scale(name):
    """Every K norm is idempotent, parameter-free, and lands on its documented token norm."""
    torch.manual_seed(0)
    d_K = 16
    norm = make_K_norm(name=name, d_K=d_K)
    assert sum(p.numel() for p in norm.parameters()) == 0          # parameter-free: no learned affine gain or bias

    x = torch.randn(2, 5, d_K) * 3.0 + 1.5                         # arbitrary offset and scale
    y = norm(x)
    assert torch.allclose(norm(y), y, atol=1e-5)                   # idempotent: applying a second time is a no-op

    token_norms = y.norm(dim=-1)
    if name == "layernorm":
        assert torch.allclose(y.mean(dim=-1), torch.zeros_like(token_norms), atol=1e-5)
        assert torch.allclose(token_norms, torch.full_like(token_norms, math.sqrt(d_K)), atol=1e-4)
    elif name == "rmsnorm":
        assert torch.allclose(token_norms, torch.full_like(token_norms, math.sqrt(d_K)), atol=1e-4)
    elif name == "sphericalnorm":
        assert torch.allclose(token_norms, torch.ones_like(token_norms), atol=1e-5)


def test_make_k_norm_rejects_unknown_name():
    """Unknown norm names fail loudly with ValueError."""
    with pytest.raises(ValueError, match="norm must be one of"):
        make_K_norm(name="batchnorm", d_K=16)


# ---------------------------------------------------------------- predictor


@pytest.mark.parametrize("norm", K_NORMS)
def test_predictor_starts_as_identity_on_normalized_k(norm):
    """Zero-initialized out_proj makes a fresh Predictor return K unchanged for any action."""
    torch.manual_seed(0)
    d_K, d_a = 16, 10
    pred = Predictor(d_K=d_K, n_A=2, d_a=d_a, depth=2, n_heads=4, norm=norm)
    k_norm = make_K_norm(name=norm, d_K=d_K)
    K = k_norm(torch.randn(2, 6, d_K))                             # already on K's normalized manifold
    a1, a2 = torch.randn(2, d_a), torch.randn(2, d_a) * 5.0

    K_hat1 = pred(K, a1)
    K_hat2 = pred(K, a2)
    assert K_hat1.shape == K.shape
    assert torch.allclose(K_hat1, K, atol=1e-5)                    # delta_K == 0 -> norm(K + 0) == K
    assert torch.allclose(K_hat1, K_hat2, atol=1e-5)               # action has no effect before training


def test_predictor_is_permutation_equivariant_over_k():
    """Permuting K's tokens permutes K_hat the same way, and changing a changes K_hat once trained."""
    torch.manual_seed(0)
    pred = Predictor(d_K=16, n_A=2, d_a=10, depth=2, n_heads=4, norm="rmsnorm").eval()
    # Non-zero out_proj weights so delta_K is active (simulating a trained predictor).
    torch.nn.init.normal_(pred.out_proj.weight, std=0.1)
    torch.nn.init.normal_(pred.out_proj.bias, std=0.1)

    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    a = torch.randn(2, 10)
    perm = torch.tensor([4, 0, 5, 2, 1, 3])                        # arbitrary permutation of the 6 tokens

    K_hat = pred(K, a)
    K_hat_perm = pred(K[:, perm], a)
    assert torch.allclose(K_hat_perm, K_hat[:, perm], atol=1e-5)   # equivariant: same tokens, permuted
    assert not torch.allclose(K_hat, pred(K, a + 2.0))             # action influences the prediction


def test_predictor_gradients_wake_up_after_first_step():
    """Step 0 updates out_proj; from step 1 onward gradients flow into transformer and action_emb."""
    torch.manual_seed(0)
    pred = Predictor(d_K=16, n_A=2, d_a=10, depth=2, n_heads=4, norm="rmsnorm")
    opt = torch.optim.AdamW(pred.parameters(), lr=1e-2)
    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    a = torch.randn(2, 10)
    target = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))

    # Step 0: out_proj receives non-zero gradients; upstream weights start at zero grad.
    opt.zero_grad()
    ((pred(K, a) - target) ** 2).mean().backward()
    assert pred.out_proj.weight.grad.abs().sum() > 0
    assert pred.out_proj.bias.grad.abs().sum() > 0
    assert pred.action_emb.vec_proj_stacked.weight.grad.abs().sum() == 0
    opt.step()

    # Step 1: out_proj is now non-zero, so gradients reach action_emb and the transformer.
    opt.zero_grad()
    ((pred(K, a) - target) ** 2).mean().backward()
    assert pred.action_emb.vec_proj_stacked.weight.grad.abs().sum() > 0
    assert pred.transformer.blocks[0].attention.to_q.weight.grad.abs().sum() > 0


def test_predictor_and_vec2tokens_reject_invalid_args_and_shapes():
    """Bad constructor counts and wrong-rank inputs raise ValueError instead of silently reshaping."""
    with pytest.raises(ValueError, match="depth"):
        Predictor(d_K=16, n_A=2, d_a=10, depth=0, n_heads=4, norm="rmsnorm")
    with pytest.raises(ValueError, match="n_tokens"):
        Vec2TokensEmbedding(d_token=16, n_tokens=0, d_vec=10)

    pred = Predictor(d_K=16, n_A=2, d_a=10, depth=1, n_heads=4, norm="rmsnorm")
    K = torch.randn(2, 6, 16)
    a = torch.randn(2, 10)
    with pytest.raises(ValueError, match="3D K"):
        pred(K[:, 0], a)                                           # missing token axis
    with pytest.raises(ValueError, match="2D input"):
        pred(K, a[:, None])                                        # accidental (B, 1, d_a) time slice


def test_kwm_det_builds_predictor_with_chunked_action_dim():
    """KWMDet wires Predictor with model_action_dim (action_dim * frameskip = 10 on Push-T)."""
    cfg = KWMDetConfig(load_encoder=False, n_K=8, d_K=32, d_obs=32, n_glob=2,
                       n_heads_perception=4, d_pos=8, n_proprio=2,
                       n_A=2, depth_predictor=2, n_heads_predictor=4)
    model = KWMDet(cfg)
    K = torch.randn(2, cfg.n_K, cfg.d_K)
    a = torch.randn(2, cfg.model_action_dim)                       # (2, 10): chunked Push-T action
    K_hat = model.predictor(K, a)
    assert K_hat.shape == (2, cfg.n_K, cfg.d_K)
