"""Building blocks: norms, sampling, KL, slot attention, pick embedding."""

import pytest
import torch

from kwm.modules.norms import (LayerNormConfig, SimNorm, SimNormConfig, SphereNorm, SphereNormConfig,
                               TokenLayerNorm)
from kwm.modules.sampling import PickEmbedding, categorical_kl, probs_from_logits, sample_onehot
from kwm.modules.slots import SlotAttention

B, N, D = 3, 6, 16


def test_norms():
    x = torch.randn(B, N, D) * 5
    s = SimNorm(SimNormConfig(group_size=4), D)(x)
    assert s.shape == x.shape
    torch.testing.assert_close(s.reshape(B, N, -1, 4).sum(-1), torch.ones(B, N, D // 4))
    torch.testing.assert_close(SphereNorm(SphereNormConfig(radius=2.0), D)(x).norm(dim=-1), torch.full((B, N), 2.0))
    ln = TokenLayerNorm(LayerNormConfig(), D)(x)
    torch.testing.assert_close(ln.mean(-1), torch.zeros(B, N), atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        SimNorm(SimNormConfig(group_size=5), D)


def test_uniform_mix_floor():
    p = probs_from_logits(torch.tensor([[100.0, -100.0, -100.0, -100.0]]), 0.01)
    assert p.min() >= 0.01 / 4 - 1e-7
    torch.testing.assert_close(p.sum(-1), torch.ones(1))


def test_sample_is_onehot_straight_through_and_reproducible():
    logits = torch.randn(B, 4, 2, 8, requires_grad=True)
    p = probs_from_logits(logits, 0.01)
    u = torch.rand_like(p)
    s = sample_onehot(p, u)
    assert s.shape == p.shape
    torch.testing.assert_close(s.detach().sum(-1), torch.ones(B, 4, 2))
    torch.testing.assert_close(s.detach(), s.detach().round())          # one-hot up to float error
    torch.testing.assert_close(sample_onehot(p, u), s)               # same uniforms, same picks
    (s * torch.randn_like(s)).sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_kl_shapes_and_zero():
    p = probs_from_logits(torch.randn(B, 4, 2, 8), 0.01)
    kl = categorical_kl(p, p)
    assert kl.shape == (B, 4)
    torch.testing.assert_close(kl, torch.zeros(B, 4), atol=1e-6, rtol=0)
    q = probs_from_logits(torch.randn(B, 4, 2, 8), 0.01)
    assert (categorical_kl(p, q) >= 0).all()


def test_slot_attention_is_a_set_function():
    sa = SlotAttention(D, iters=2).eval()
    x, eps = torch.randn(B, N, D), torch.randn(B, 5, D)
    q = sa(x, eps)
    assert q.shape == (B, 5, D)
    perm = torch.randperm(N)
    torch.testing.assert_close(sa(x[:, perm], eps), q, atol=1e-5, rtol=1e-4)  # invariant over inputs
    sperm = torch.randperm(5)
    torch.testing.assert_close(sa(x, eps[:, sperm]), q[:, sperm], atol=1e-5, rtol=1e-4)  # equivariant over slots
    assert sa(x, torch.randn(B, 9, D)).shape == (B, 9, D)               # N_s is just the draw count


def test_pick_embedding():
    emb = PickEmbedding(D, 2, 8)
    slots = torch.randn(B, 4, D)
    picks = torch.nn.functional.one_hot(torch.randint(0, 8, (B, 4, 2)), 8).float()
    out = emb(slots, picks)
    assert out.shape == (B, 4, D)
    expected = slots + emb.tables[0][picks[..., 0, :].argmax(-1)] + emb.tables[1][picks[..., 1, :].argmax(-1)]
    torch.testing.assert_close(out, expected)
