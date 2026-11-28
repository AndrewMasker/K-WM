"""Every registered model implements the WorldModel interface with consistent shapes."""

import pytest
import torch

from kwm.models.base import WorldModel
from kwm.registry import MODELS, build
from kwm.types import Belief
from tests.conftest import compose_cfg
from kwm.config import validate

B = 2


def test_all_models_subclass_the_interface():
    for name in MODELS.names():
        assert issubclass(MODELS.get(name).cls, WorldModel), name


def _obs(model):
    m = model.cfg.modalities["image"]
    return {"image": torch.randn(B, m.n_tokens, m.dim)}


def test_filter_loop_shapes(model):
    c = model.cfg
    belief = model.init_belief(_obs(model))
    assert isinstance(belief, Belief)
    assert belief.k.shape == (B, c.n_k, c.d)
    assert belief.pi.shape == (B, c.n_s, c.n_groups, c.n_options)
    a = torch.randn(B, c.action_chunk, c.action_dim)
    prior = model.predict(belief, a)
    assert prior.k.shape == belief.k.shape and prior.slots.shape == (B, c.n_s, c.d)
    post = model.correct(prior, _obs(model))
    assert post.k.shape == belief.k.shape
    torch.testing.assert_close(post.k_hat, prior.k_hat)                  # C corrects P's prediction
    n_o = c.modalities["image"].n_tokens
    p = model.targets["image"].out_dim
    assert model.decode(post).shape == (B, n_o, p)
    assert model.target(_obs(model)).shape == (B, n_o, p)
    assert model.proprio(post).shape == (B, c.proprio_dim)
    other = model.resample(post)
    assert other.k.shape == post.k.shape
    rollout = model.imagine(post, torch.randn(B, 3, c.action_chunk, c.action_dim))
    assert len(rollout) == 3


def test_shared_noise_gives_identical_worlds(model):
    model.eval()
    belief = model.init_belief(_obs(model))
    a = torch.randn(B, model.cfg.action_chunk, model.cfg.action_dim)
    noise = model.draw_noise(B)
    torch.testing.assert_close(model.predict(belief, a, noise).k, model.predict(belief, a, noise).k)
    torch.testing.assert_close(model.resample(belief, noise).k, model.resample(belief, noise).k)


def test_belief_repeat_and_index(model):
    belief = model.init_belief(_obs(model))
    rep = belief.repeat(3)
    assert rep.batch_size == 3 * B
    torch.testing.assert_close(rep.index(slice(B, 2 * B)).k, belief.k)


def test_loss_runs_and_backprops(model, losses, batch):
    out = model.loss(batch, losses)
    assert torch.isfinite(out.total)
    assert set(out.terms) == {"rec", "dyn", "rep", "prop", "var"}          # roll has weight 0
    out.total.backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    for part in ("P.", "C.", "F.", "D."):
        assert any(g is not None and g.abs().sum() > 0 for n, g in grads.items() if n.startswith(part)), part


def test_first_step_can_draw_more_slots(losses, batch):
    t = validate(compose_cfg("train", ["experiment=debug", "model.first_step_slots=8"]))
    model = build(MODELS, t["model"])
    out = model.loss(batch, losses)
    assert torch.isfinite(out.total)


def test_dino_wm_stub_raises_clearly():
    t = validate(compose_cfg("train", ["experiment=dino_wm_pusht"]))
    model = build(MODELS, t["model"])
    with pytest.raises(NotImplementedError, match="DINO-WM"):
        model.init_belief({"image": torch.randn(1, 256, 384)})
