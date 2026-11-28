"""P, C (with R), F and D: shapes and set symmetries."""

import inspect

import torch

B = 2


def _sizes(model):
    c = model.cfg
    return c, c.modalities["image"].n_tokens, c.modalities["image"].dim


def _inputs(model):
    c, n_o, d_o = _sizes(model)
    k = torch.randn(B, c.n_k, c.d)
    a = torch.randn(B, c.action_chunk, c.action_dim)
    noise = model.draw_noise(B)
    obs = {"image": torch.randn(B, n_o, d_o)}
    return c, k, a, noise, obs


def test_predictor_shapes(model):
    c, k, a, noise, _ = _inputs(model)
    k_hat, slots, pi_hat = model.P(k, a, noise.eps)
    assert k_hat.shape == (B, c.n_k, c.d)
    assert slots.shape == (B, c.n_s, c.d)
    assert pi_hat.shape == (B, c.n_s, c.n_groups, c.n_options)
    torch.testing.assert_close(pi_hat.sum(-1), torch.ones(B, c.n_s, c.n_groups))
    torch.testing.assert_close(model.P.probs(k_hat, slots), pi_hat)
    assert model.P(k, None, noise.eps)[0].shape == k_hat.shape           # first step: no action


def test_readout_and_corrector_shapes(model):
    c, k, a, noise, obs = _inputs(model)
    k_hat, slots, _ = model.P(k, a, noise.eps)
    z, attn = model.C.readout(k_hat, obs)
    assert z.shape == (B, c.n_k, c.d)                                    # one perception token per k
    assert attn.shape == (B, c.n_k, obs["image"].shape[1])
    pi, aux = model.C(k_hat, slots, obs)
    assert pi.shape == (B, c.n_s, c.n_groups, c.n_options)
    assert set(aux) == {"z", "readout_attn"}


def test_fold_never_sees_the_observation(model):
    params = list(inspect.signature(model.F.forward).parameters)
    assert params == ["k_hat", "slots", "picks"]


def test_fold_shapes_and_symmetries(model):
    model.eval()
    c, k, a, noise, _ = _inputs(model)
    k_hat, slots, pi_hat = model.P(k, a, noise.eps)
    picks = torch.nn.functional.one_hot(torch.randint(0, c.n_options, (B, c.n_s, c.n_groups)), c.n_options).float()
    out = model.F(k_hat, slots, picks)
    assert out.shape == (B, c.n_k, c.d)
    pk, ps = torch.randperm(c.n_k), torch.randperm(c.n_s)
    torch.testing.assert_close(model.F(k_hat[:, pk], slots, picks), out[:, pk], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(model.F(k_hat, slots[:, ps], picks[:, ps]), out, atol=1e-5, rtol=1e-4)
    # N_s can change without retraining
    more = torch.nn.functional.one_hot(torch.randint(0, c.n_options, (B, 2 * c.n_s, c.n_groups)), c.n_options).float()
    assert model.F(k_hat, torch.randn(B, 2 * c.n_s, c.d), more).shape == out.shape


def test_decoder_shapes(model):
    c, n_o, _ = _sizes(model)
    k = torch.randn(B, c.n_k, c.d)
    p = model.targets["image"].out_dim
    assert model.D(k, "image").shape == (B, n_o, p)
    idx = torch.randint(0, n_o, (B, 5))
    assert model.D(k, "image", idx).shape == (B, 5, p)
    assert model.proprio_head(k).shape == (B, c.proprio_dim)


def test_target_is_fixed(model):
    _, n_o, d_o = _sizes(model)
    obs = torch.randn(B, n_o, d_o)
    t = model.targets["image"](obs)
    assert not t.requires_grad
    assert not any(p.requires_grad for p in model.targets.parameters())
