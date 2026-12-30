"""Mixed-precision tests: losses and planning costs stay float32 under bf16 autocast, for every model.

Training and evaluation run inside ``torch.autocast`` with bf16 on Ampere and
newer GPUs (kwm/perf.py). Autocast picks a dtype per operation, not per input:
``bmm``, ``matmul`` and ``einsum`` return bf16 even when both inputs are
float32, and element-wise math keeps whatever dtype it is given. So a loss term
can lose precision without any error, and a test that only passes bf16 *inputs*
does not notice. These tests turn autocast on, on the CPU. The CPU's per-op
dtype lists differ a little from CUDA's, so they check the code's own casts, not
every CUDA kernel.

Run with zero network downloads::

    uv run pytest tests/test_precision.py
"""

from __future__ import annotations

import pytest
import torch

from kwm.models.kwm_core import KWMBase
from kwm.models.kwm_lp import KWMLp, rdmreg_loss
from tests.test_belief_planning import _random_obs, _tiny_dino_wm, _tiny_kwm_patch
from tests.test_kwm_lp import _tiny_kwm_lp

MODELS = {                                                  # model name -> a tiny model with every dropout and noise at 0
    "dino_wm": _tiny_dino_wm,
    "kwm_patch": _tiny_kwm_patch,
    "kwm_lp": lambda: _tiny_kwm_lp(seed=0, wake_dynamics=True).eval(),
}


def _bf16_autocast(enabled: bool = True) -> torch.autocast:
    """The autocast context of kwm/train.py and kwm/eval.py, on the CPU."""
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled)


def _random_window(model, batch: int = 4) -> dict:
    """One random cached-token training batch of ``model.train_window()`` frames."""
    frames, _ = model.train_window()
    action = torch.randn(batch, frames, model.cfg.model_action_dim, generator=torch.Generator().manual_seed(1))
    return {"obs": _random_obs(model, b=batch, t=frames, seed=2), "action": action}


# ---------------------------------------------------------- loss terms


def _var_floor(x: torch.Tensor) -> torch.Tensor:
    """``KWMBase.var_floor`` on a tiny model (it reads ``gamma_var`` and ``K_norm`` from the config)."""
    return _tiny_kwm_lp().var_floor(x)


def _rdmreg(**kwargs):
    """``rdmreg_loss`` with a fixed seed, so every call draws the same targets and directions."""
    return lambda x: rdmreg_loss(x, n_slices=64, generator=torch.Generator().manual_seed(0), **kwargs)


LOSS_TERMS = {                                              # every hand-written loss term, as a function of one (32, 6, 16) tensor
    "rdmreg_laplace": _rdmreg(prior="laplace"),
    "rdmreg_laplace_slice_only": _rdmreg(prior="laplace", axis_weight=0.0),
    "rdmreg_dense_gaussian": _rdmreg(prior="gaussian", rectify=False),
    "var_floor": _var_floor,
    "token_dist": lambda x: KWMBase.token_dist(x, x.detach().flip(0)).mean(),
    "target_dist": lambda x: KWMLp.target_dist(x, x.detach().flip(0)).mean(),
}


@pytest.mark.parametrize("name", LOSS_TERMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loss_terms_are_unchanged_by_bf16_autocast(name, dtype):
    """Each loss term gives the float32 value and gradient under autocast, for float32 and for bf16 inputs."""
    term = LOSS_TERMS[name]
    # Std 0.45 sits just below gamma_var = 0.5, where rounding hurts var_floor most.
    x = 0.5 + 0.45 * torch.randn(32, 6, 16, generator=torch.Generator().manual_seed(3))
    x = x.to(torch.bfloat16)                                # values both dtypes can hold exactly, so only the math differs

    x_ref = x.float().requires_grad_(True)
    ref = term(x_ref)                                       # reference: float32 input, no autocast
    ref.backward()

    x_amp = x.to(dtype).requires_grad_(True)
    with _bf16_autocast():
        out = term(x_amp)
    out.backward()                                          # outside autocast, as in kwm/train.py

    assert out.dtype == torch.float32, f"{name} was computed in {out.dtype}"
    assert out.item() == pytest.approx(ref.item(), rel=1e-6)
    err = (x_amp.grad.float() - x_ref.grad).norm() / x_ref.grad.norm()
    limit = 1e-6 if dtype == torch.float32 else 5e-3        # a bf16 input stores its gradient in bf16 (8 significant bits)
    assert err.item() < limit, f"{name} gradient is off by {err.item():.1%}"


# -------------------------------------------------------- whole models


@pytest.mark.parametrize("name", MODELS)
def test_model_losses_are_float32_under_bf16_autocast(name):
    """Every entry a model logs, and its total loss, is float32 under autocast and close to the fp32 run."""
    model = MODELS[name]()
    batch = _random_window(model)
    results = {}
    for amp in (False, True):
        torch.manual_seed(0)                                # same K_0 draws, patches, targets and directions both times
        with _bf16_autocast(enabled=amp):
            results[amp] = model.loss(batch)

    total, parts = results[True]
    ref_total, ref_parts = results[False]
    assert total.dtype == torch.float32
    assert {k: v.dtype for k, v in parts.items() if v.dtype != torch.float32} == {}
    assert total.item() == pytest.approx(ref_total.item(), rel=0.02)
    for k, v in parts.items():                              # the networks do run in bf16, so close but not equal
        assert v.item() == pytest.approx(ref_parts[k].item(), rel=0.05, abs=0.01), k

    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize(("name", "alpha"), [
    ("dino_wm", 1.0), ("dino_wm", 0.0), ("kwm_patch", 1.0), ("kwm_patch", 0.0),
    ("kwm_lp", 1.0), ("kwm_lp", 0.0),
])
def test_goal_cost_is_float32_under_bf16_autocast(name, alpha):
    """CEM ranks candidates on float32 costs: bf16 would tie costs closer than about 0.4%.

    ``alpha=0`` checks the visual term alone, because adding a float32 proprio
    term would turn a bf16 sum back into float32 and hide the rounding.
    """
    model = MODELS[name]()
    obs, goal_obs = _random_obs(model, b=6, seed=4), _random_obs(model, b=6, seed=5)
    costs = {}
    for amp in (False, True):
        with torch.inference_mode(), _bf16_autocast(enabled=amp):
            kwargs = {} if name == "dino_wm" else {"generator": torch.Generator().manual_seed(6)}  # K_0 is random in K-WM only
            belief = model.init_belief(obs, **kwargs)
            action = torch.randn(6, model.cfg.model_action_dim, generator=torch.Generator().manual_seed(7))
            costs[amp] = model.goal_cost(model.predict(belief, action), model.encode_goal(goal_obs), alpha=alpha)
    assert costs[True].dtype == torch.float32 and costs[True].shape == (6,)
    assert torch.allclose(costs[True], costs[False], rtol=0.05, atol=0.01)


@pytest.mark.parametrize("name", ("kwm_patch", "kwm_lp"))
def test_rollout_steps_zero_sphericalnorm_losses_stay_float32_under_bf16_autocast(name):
    """Disabled Stage-2 zero tensors stay float32 under sphericalnorm + bf16 autocast (no bf16 zeros)."""
    from dataclasses import replace

    model = MODELS[name]()
    cfg = replace(model.cfg, K_norm="sphericalnorm", loss=replace(model.cfg.loss, rollout_steps=0))
    model = type(model)(cfg, load_encoder=False).eval()
    batch = _random_window(model)
    with _bf16_autocast():
        total, parts = model.loss(batch)
    assert total.dtype == torch.float32
    assert {k: v.dtype for k, v in parts.items() if v.dtype != torch.float32} == {}


def test_dino_wm_objective_last_is_float32_on_bf16_inputs():
    """objective_last casts inputs to float32 so bf16 predictions never truncate candidate rankings."""
    from kwm.models.dino_wm.planning import objective_last

    pred = {"visual": torch.randn(4, 2, 16, 8, dtype=torch.bfloat16), "proprio": torch.randn(4, 2, 4, dtype=torch.bfloat16)}
    goal = {"visual": torch.randn(4, 1, 16, 8, dtype=torch.bfloat16), "proprio": torch.randn(4, 1, 4, dtype=torch.bfloat16)}
    with _bf16_autocast():
        cost = objective_last(pred, goal, alpha=1.0)
    assert cost.dtype == torch.float32 and cost.shape == (4,)


def test_kwm_patch_optional_losses_and_live_rollout_start_stay_float32_under_bf16_autocast():
    """Optional L_pred_viz, L_init_rec_viz, and detach_rollout_start=False keep every logged loss in float32 under bf16."""
    from dataclasses import replace

    base = _tiny_kwm_patch()
    cfg = replace(
        base.cfg,
        loss=replace(base.cfg.loss, l_rec_viz=0.0, l_pred_viz=1.0, l_init_rec_viz=0.5, detach_rollout_start=False),
    )
    model = type(base)(cfg, load_encoder=False).eval()
    batch = _random_window(model)
    with _bf16_autocast():
        total, parts = model.loss(batch)
    assert total.dtype == torch.float32
    assert {k: v.dtype for k, v in parts.items() if v.dtype != torch.float32} == {}
    assert parts["L_rec_viz"].item() == 0.0 and parts["L_pred_viz"].item() > 0.0 and parts["L_init_rec_viz"].item() > 0.0

