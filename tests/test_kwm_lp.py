"""Unit and end-to-end tests for learned-target Lp K-WM (``kwm/models/kwm_lp``).

Run on CPU with zero network downloads::

    uv run pytest tests/test_kwm_lp.py
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
import torch
from omegaconf.errors import ConfigKeyError
from torch import nn

from kwm.models.kwm_core import CorrectorConfig, PerceptionConfig, PredictorConfig, ProprioReadoutConfig
from kwm.models.kwm_lp import (
    KWMLp,
    KWMLpConfig,
    LpGoal,
    LpLossConfig,
    ObsHead,
    ObsHeadConfig,
    RDMRegConfig,
    TargetEncoder,
    TargetEncoderConfig,
    rdmreg_loss,
    rdmreg_loss_parts,
    rdmreg_quantiles,
    rectified_moments,
    rep_relu,
    resolve_rdmreg_params,
    sample_rdmreg_target,
)
from kwm.perf import ResolvedPerf
from kwm.planning import BeliefCEMConfig, plan_belief_cem
from kwm.runs import load_checkpoint, save_checkpoint
from tests.test_pipeline import TINY_CEM, TINY_KWM_LP, compose_cfg


def _tiny_kwm_lp(
    seed: int = 0,
    *,
    prior: str = "laplace",
    rectify: bool = True,
    mu: float = 0.0,
    scale: float | None = None,
    axis_weight: float = 1.0,
    surrogate: str = "softplus",
    rollout_steps: int = 2,
    wake_dynamics: bool = False,
) -> KWMLp:
    """Build a tiny CPU-friendly KWMLp without DINOv2 (cached-token dims: 9 patches x 8)."""
    torch.manual_seed(seed)
    cfg = KWMLpConfig(
        load_encoder=False, n_K=4, d_K=16, d_target=12, init_belief_steps=1,
        n_patches=9, visual_dim=8, action_dim=2, frameskip=5, proprio_dim=4,
        perception=PerceptionConfig(d_obs=16, n_glob=2, n_heads=2, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=1, n_heads=2, dropout=0.0, noise_scale=0.0),
        corrector=CorrectorConfig(depth=1, n_heads=2, dropout=0.0, noise_scale=0.0),
        proprio_readout=ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2, dropout=0.0),
        target_encoder=TargetEncoderConfig(
            d_obs=16, d_pos=8, n_queries=2, d_enc=16, depth=1, n_heads=2, d_proj=24, dropout=0.0,
        ),
        obs_head=ObsHeadConfig(n_queries=2, d_head=16, depth=1, n_heads=2, dropout=0.0),
        rdmreg=RDMRegConfig(
            prior=prior, rectify=rectify, mu=mu, scale=scale, n_slices=32,
            axis_weight=axis_weight, rep_relu_surrogate=surrogate,
        ),
        loss=LpLossConfig(window_len=5, rollout_steps=rollout_steps),
    )
    model = KWMLp(cfg)
    if wake_dynamics:
        # Step zero-init P/C heads away from zero so actions move K during planning tests.
        with torch.no_grad():
            nn.init.normal_(model.predictor.out_proj.weight, std=0.1)
            nn.init.normal_(model.corrector.out_proj.weight, std=0.1)
    return model


def _random_batch(model: KWMLp, batch: int = 4, frames: int = 5, seed: int = 0) -> dict:
    """Build a synthetic cached-token training window batch matching ``model.cfg``."""
    g = torch.Generator().manual_seed(seed)
    c = model.cfg
    return {
        "obs": {
            "visual": torch.randn(batch, frames, c.n_patches, c.visual_dim, generator=g),
            "proprio": torch.randn(batch, frames, c.proprio_dim, generator=g),
        },
        "action": torch.randn(batch, frames, c.model_action_dim, generator=g),
    }


# ------------------------------------------------------------- config


def test_kwm_lp_config_is_torch_free():
    """Importing kwm.models.kwm_lp.config must not import torch (Hydra schema rule)."""
    code = "import sys, kwm.models.kwm_lp.config; assert 'torch' not in sys.modules"
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_kwm_lp_config_rejects_invalid_and_unknown_keys():
    """Defaults match the schema, and invalid sub-config values or removed/unknown keys fail loudly."""
    default_cfg = KWMLpConfig()
    assert default_cfg.d_target == 64 and default_cfg.rdmreg.axis_weight == 1.0

    with pytest.raises(ValueError, match="d_target"):
        KWMLpConfig(d_target=0)
    with pytest.raises(ValueError, match="prior"):
        RDMRegConfig(prior="cauchy")
    with pytest.raises(ValueError, match="rep_relu_surrogate"):
        RDMRegConfig(rep_relu_surrogate="silu")
    with pytest.raises(ValueError, match="scale"):
        RDMRegConfig(scale=0.0)
    with pytest.raises(ValueError, match="n_slices"):
        RDMRegConfig(n_slices=0)
    with pytest.raises(ValueError, match="axis_weight"):
        RDMRegConfig(axis_weight=-0.1)
    with pytest.raises(ValueError, match="n_queries"):
        TargetEncoderConfig(n_queries=0)
    with pytest.raises(ValueError, match="divisible"):
        TargetEncoderConfig(d_enc=15, n_heads=4)
    with pytest.raises(ValueError, match="n_queries"):
        ObsHeadConfig(n_queries=0)
    with pytest.raises(ValueError, match="l_rdmreg"):
        LpLossConfig(l_rdmreg=-0.1)
    with pytest.raises(ValueError, match="l_prop"):
        LpLossConfig(l_prop=-0.1)
    with pytest.raises(ConfigKeyError):
        KWMLp.from_config({"load_encoder": False, "unknown_key": 1})
    with pytest.raises(ConfigKeyError):
        KWMLp.from_config({"load_encoder": False, "target_encoder": {"n_proprio": 4}})


# ------------------------------------------------------ RepReLU & RDMReg


def test_rep_relu_forward_is_exact_relu_and_softplus_backward_stays_positive():
    """RepReLU outputs exact ReLU forward; softplus keeps positive slope below -0.75 while gelu flips sign."""
    x_vals = torch.tensor([-2.5, -1.4, -0.5, 0.0, 0.8, 2.0])

    x_sp = x_vals.clone().requires_grad_(True)
    y_sp = rep_relu(x_sp, surrogate="softplus")
    assert torch.equal(y_sp, x_vals.relu())                                   # exact ReLU forward (true zeros)
    y_sp.sum().backward()
    assert torch.allclose(x_sp.grad, torch.sigmoid(x_vals), atol=1e-6)        # softplus' = sigmoid > 0 everywhere
    assert torch.all(x_sp.grad > 0.0)                                         # never flips sign even at x = -2.5

    x_ge = x_vals.clone().requires_grad_(True)
    y_ge = rep_relu(x_ge, surrogate="gelu")
    assert torch.equal(y_ge, x_vals.relu())                                   # exact ReLU forward
    y_ge.sum().backward()
    assert x_ge.grad[1].item() < 0.0                                          # GELU'(-1.4) < 0 (known non-monotonic dip)
    assert x_ge.grad[3].item() == pytest.approx(0.5, abs=1e-6)                # GELU'(0) = 0.5

    with pytest.raises(ValueError, match="surrogate"):
        rep_relu(x_vals, surrogate="unknown")


@pytest.mark.parametrize(
    ("prior", "rectify", "mu", "expected_zero_frac"),
    [
        ("laplace", True, 0.0, 0.5),
        ("laplace", True, -0.7, 1.0 - 0.5 * math.exp(-0.7 * math.sqrt(2.0))),
        ("laplace", True, 0.5, 0.5 * math.exp(-0.5 * math.sqrt(2.0))),
        ("gaussian", True, 0.0, 0.5),
        ("gaussian", True, -0.5, 0.5 * (1.0 + math.erf(0.5 / math.sqrt(2.0)))),
        ("laplace", False, 0.0, 0.0),
        ("gaussian", False, 0.0, 0.0),
    ],
)
def test_rdmreg_unit_post_rectification_variance_and_sparsity_match_monte_carlo(prior, rectify, mu, expected_zero_frac):
    """scale=None yields exact marginal variance 1.0 and preserves P(Y == 0) across priors, rectify, and mu."""
    eff_mu, eff_scale = resolve_rdmreg_params(prior, rectify, mu, scale=None)
    ana_mean, ana_var = rectified_moments(prior, rectify, eff_mu, eff_scale)
    assert ana_var == pytest.approx(1.0, abs=1e-6)                            # analytical post-rectification variance = 1

    gen = torch.Generator().manual_seed(123)
    samples = sample_rdmreg_target((200_000,), prior=prior, rectify=rectify, mu=mu, scale=None, generator=gen)
    assert samples.mean().item() == pytest.approx(ana_mean, abs=2e-2)
    assert samples.var(unbiased=False).item() == pytest.approx(1.0, abs=3e-2)
    assert (samples == 0.0).float().mean().item() == pytest.approx(expected_zero_frac, abs=1e-2)
    if rectify:
        assert torch.all(samples >= 0.0)


def test_rdmreg_explicit_scale_is_preserved():
    """Passing an explicit rdmreg.scale bypasses auto unit-variance normalization."""
    eff_mu, eff_scale = resolve_rdmreg_params("laplace", True, 0.0, scale=0.5 ** 0.5)
    assert eff_mu == 0.0 and eff_scale == pytest.approx(0.5 ** 0.5)
    _, var = rectified_moments("laplace", True, eff_mu, eff_scale)
    assert var == pytest.approx(0.375, abs=1e-6)                              # unit pre-ReLU variance -> 0.375 post-ReLU


def test_rdmreg_loss_defeats_collapse_and_handles_edge_cases():
    """RDMReg penalizes zero collapse, rank collapse, and correlated dims; returns 0 on B < 2; handles bf16."""
    gen = torch.Generator().manual_seed(7)
    B, T, d = 64, 4, 16

    # Matched draws from the exact target have small finite-sample W_2^2.
    y_match = sample_rdmreg_target((B, T, d), prior="laplace", rectify=True, generator=gen)
    loss_match = rdmreg_loss(y_match, prior="laplace", rectify=True, n_slices=128, generator=gen)

    # Total collapse (all zeros) has large loss and clean non-zero gradient pulling points away from 0.
    e_zero = torch.zeros(B, T, d, requires_grad=True)
    loss_zero = rdmreg_loss(e_zero, prior="laplace", rectify=True, n_slices=128, generator=gen)
    loss_zero.backward()
    assert loss_zero.item() > 5.0 * loss_match.item()
    assert e_zero.grad is not None and torch.isfinite(e_zero.grad).all() and e_zero.grad.abs().mean().item() > 1e-4

    # Dimensional / rank collapse (only dim 0 active) and redundant dims (all dims equal to dim 0) are penalized.
    e_rank1 = torch.zeros(B, T, d)
    e_rank1[:, :, 0] = y_match[:, :, 0]
    loss_rank1 = rdmreg_loss(e_rank1, prior="laplace", rectify=True, n_slices=128, generator=gen)
    assert loss_rank1.item() > 4.0 * loss_match.item()

    e_corr = y_match[:, :, 0:1].expand(B, T, d).clone()
    _, slice_match, _ = rdmreg_loss_parts(y_match, prior="laplace", rectify=True, n_slices=128, generator=gen)
    loss_corr, slice_corr, _ = rdmreg_loss_parts(e_corr, prior="laplace", rectify=True, n_slices=128, generator=gen)
    assert slice_corr.item() > 4.0 * slice_match.item()                       # random slices strongly penalize correlated dims
    assert loss_corr.item() > 2.5 * loss_match.item()                         # combined total stays well above matched floor

    # 2D input, B < 2 edge case, and bf16 input all stay finite and float32.
    loss_2d = rdmreg_loss(y_match[:, 0].to(torch.bfloat16), n_slices=32, generator=gen)
    assert loss_2d.dtype == torch.float32 and torch.isfinite(loss_2d)
    assert rdmreg_loss(torch.zeros(1, T, d)).item() == 0.0                    # B = 1 returns 0 (matches var_floor)


def test_rankme_catches_redundancy_that_rdmreg_barely_penalizes():
    """At B=32, d=128, copying 16 coordinates 8 times costs little RDMReg but drops RankMe from about 121 to 15."""
    from kwm.suites.diagnostics import _rankme

    gen = torch.Generator().manual_seed(0)
    full = sample_rdmreg_target((2048, 128), generator=gen)                   # independent coordinates: the target itself
    copied = sample_rdmreg_target((2048, 16), generator=gen).repeat(1, 8)     # right marginals, only 16 distinct coordinates

    def _loss(e: torch.Tensor) -> float:
        """Mean RDMReg loss over the 64 batches of 32 in ``e``."""
        return rdmreg_loss(e.view(64, 32, 128).transpose(0, 1), generator=gen).item()

    floor, redundant, collapsed = _loss(full), _loss(copied), _loss(torch.zeros_like(full))
    assert floor < redundant < 0.25 * collapsed                               # ordered correctly, but redundancy is cheap
    assert _rankme(full.numpy())[0] > 100.0 and _rankme(copied.numpy())[0] < 20.0


@pytest.mark.parametrize(
    ("prior", "rectify", "mu", "expected_zero_frac"),
    [
        ("laplace", True, 0.0, 0.5),
        ("laplace", True, -0.7, 1.0 - 0.5 * math.exp(-0.7 * math.sqrt(2.0))),
        ("gaussian", True, 0.0, 0.5),
        ("gaussian", True, -0.5, 0.5 * (1.0 + math.erf(0.5 / math.sqrt(2.0)))),
        ("laplace", False, 0.0, 0.0),
        ("gaussian", False, 0.0, 0.0),
    ],
)
def test_rdmreg_quantiles_match_priors_and_reject_invalid_n(prior, rectify, mu, expected_zero_frac):
    """Exact midpoint quantiles are sorted, float32, and converge to the target's exact moments and sparsity."""
    eff_mu, eff_scale = resolve_rdmreg_params(prior, rectify, mu, scale=None)
    ana_mean, ana_var = rectified_moments(prior, rectify, eff_mu, eff_scale)

    q = rdmreg_quantiles(4096, prior=prior, rectify=rectify, mu=mu, scale=None)
    assert q.shape == (4096,) and q.dtype == torch.float32
    assert torch.all(q[1:] >= q[:-1])                                         # monotonically non-decreasing
    assert q.mean().item() == pytest.approx(ana_mean, abs=5e-3)
    assert q.var(unbiased=False).item() == pytest.approx(ana_var, abs=1e-2)
    assert (q == 0.0).float().mean().item() == pytest.approx(expected_zero_frac, abs=5e-3)

    with pytest.raises(ValueError, match="n must be >= 1"):
        rdmreg_quantiles(0, prior=prior, rectify=rectify)


def test_rdmreg_axis_aligned_penalizes_bimodal_collapse_and_respects_axis_weight():
    """Axis-aligned 1D W_2^2 catches bimodal/always-on coordinate collapse much more strongly than random slices."""
    gen = torch.Generator().manual_seed(11)
    B, T, d = 32, 4, 64

    # 1. Exact quantile-matched tensor has zero axis_loss.
    q = rdmreg_quantiles(B, prior="laplace", rectify=True)
    e_exact_q = q[:, None, None].expand(B, T, d).clone()
    total_q, slice_q, axis_q = rdmreg_loss_parts(e_exact_q, n_slices=64, axis_weight=1.0, generator=gen)
    assert axis_q.item() == pytest.approx(0.0, abs=1e-6)
    assert total_q.item() == pytest.approx(slice_q.item(), abs=1e-6)

    # 2. Bimodal std / always-on coordinate collapse (1/3 high-std rectified, 2/3 tight positive bump around 0.55).
    y_match = sample_rdmreg_target((B, T, d), prior="laplace", rectify=True, generator=gen)
    e_bimodal = torch.empty_like(y_match)
    k = d // 3
    e_bimodal[:, :, :k] = 1.55 * sample_rdmreg_target((B, T, k), prior="laplace", rectify=True, generator=gen)
    e_bimodal[:, :, k:] = (0.55 + 0.20 * torch.randn((B, T, d - k), generator=gen)).clamp(min=0.0)

    _, slice_m, axis_m = rdmreg_loss_parts(y_match, n_slices=256, axis_weight=1.0, generator=torch.Generator().manual_seed(0))
    tot_b, slice_b, axis_b = rdmreg_loss_parts(e_bimodal, n_slices=256, axis_weight=1.0, generator=torch.Generator().manual_seed(0))
    assert tot_b.item() == pytest.approx((slice_b + axis_b).item(), abs=1e-6)
    axis_jump = axis_b.item() - axis_m.item()
    slice_jump = slice_b.item() - slice_m.item()
    assert axis_jump > 4.0 * max(slice_jump, 1e-6)                            # axis term catches bimodal bump far harder

    # 3. axis_weight=0.0 equals pure random-slice RDMReg with zero gradient from axis_loss.
    e_req = e_bimodal.clone().requires_grad_(True)
    tot_0, slice_0, axis_0 = rdmreg_loss_parts(e_req, n_slices=64, axis_weight=0.0, generator=torch.Generator().manual_seed(5))
    assert torch.equal(tot_0, slice_0) and not axis_0.requires_grad and axis_0.item() > 0.0
    tot_0.backward()
    grad_0 = e_req.grad.clone()

    e_slice = e_bimodal.clone().requires_grad_(True)
    _, slice_only, _ = rdmreg_loss_parts(e_slice, n_slices=64, axis_weight=1.0, generator=torch.Generator().manual_seed(5))
    slice_only.backward()
    assert torch.allclose(grad_0, e_slice.grad, atol=1e-6)                    # zero axis gradient when axis_weight=0

    # 4. B < 2 returns three float32 zeros; axis_weight < 0 raises.
    z_tot, z_sl, z_ax = rdmreg_loss_parts(torch.zeros(1, T, d))
    assert z_tot.item() == 0.0 and z_sl.item() == 0.0 and z_ax.item() == 0.0
    assert z_tot.dtype == z_sl.dtype == z_ax.dtype == torch.float32
    with pytest.raises(ValueError, match="axis_weight"):
        rdmreg_loss_parts(y_match, axis_weight=-0.5)


# ---------------------------------------------- TargetEncoder & ObsHead


def test_target_encoder_is_visual_only_stateless_and_projector_has_no_dropout():
    """TargetEncoder is visual-only, stateless across batch order, emits non-negative codes, and has no projector dropout."""
    torch.manual_seed(0)
    enc = TargetEncoder(
        d_obs=16, n_patches=9, d_pos=8, d_viz=8,
        n_queries=3, d_enc=16, depth=2, n_heads=2, d_proj=24, d_target=12,
        dropout=0.1, rectify=True, rep_relu_surrogate="softplus",
    ).eval()
    assert not hasattr(enc, "proprio_embedding")                              # strictly visual-only: no proprio shortcut
    assert not any(isinstance(m, nn.Dropout) for m in enc.projector.modules())  # projector never has dropout

    visual = torch.randn(4, 9, 8)
    out = enc(visual)
    assert out.shape == (4, 12)
    assert torch.all(out >= 0.0)                                              # rectified non-negative output

    perm = torch.tensor([2, 0, 3, 1])
    out_perm = enc(visual[perm])
    assert torch.allclose(out_perm, out[perm], atol=1e-5)                     # independent per frame (stateless)

    with pytest.raises(ValueError, match="3D"):
        enc(visual[0])                                                        # rejects unbatched 2D input

    # KWMLp.encode_goal visual target is invariant to obs["proprio"], while goal.proprio tracks it.
    model = _tiny_kwm_lp(seed=1).eval()
    obs_a = {"visual": torch.randn(2, 1, 9, 8), "proprio": torch.randn(2, 1, 4)}
    obs_b = {"visual": obs_a["visual"].clone(), "proprio": obs_a["proprio"] + 50.0}
    goal_a, goal_b = model.encode_goal(obs_a), model.encode_goal(obs_b)
    assert torch.allclose(goal_a.target, goal_b.target, atol=1e-6)
    assert not torch.allclose(goal_a.proprio, goal_b.proprio)


def test_obs_head_is_permutation_invariant_over_K():
    """ObsHead output is invariant to permuting K's token axis, and respects rectify=False for dense ablations."""
    torch.manual_seed(1)
    K = torch.randn(3, 6, 16)
    perm = torch.randperm(6)

    head_sparse = ObsHead(n_queries=3, d_head=16, depth=1, n_heads=2, d_K=16, d_target=12, rectify=True).eval()
    y1 = head_sparse(K)
    y2 = head_sparse(K[:, perm])
    assert y1.shape == (3, 12) and torch.all(y1 >= 0.0)
    assert torch.allclose(y1, y2, atol=1e-5)                                  # permutation-invariant over K

    head_dense = ObsHead(n_queries=3, d_head=16, depth=1, n_heads=2, d_K=16, d_target=12, rectify=False).eval()
    y_dense = head_dense(K)
    assert (y_dense < 0.0).any()                                              # dense mode allows negative coordinates


# ----------------------------------------------------------- KWMLp model


def test_kwm_lp_uses_shared_proprio_readout_without_visual_decoder_and_matches_weighted_sum():
    """KWMLp has shared D_prop and no visual D_vis, matches hand-weighted loss, ignores last action, and handles rollout_steps=0 / B=1."""
    model = _tiny_kwm_lp(seed=2)
    assert not hasattr(model, "decoder")
    assert hasattr(model, "proprio_readout")
    # E and R must not share parameters.
    e_ids = {id(p) for p in model.target_encoder.parameters()}
    r_ids = {id(p) for p in model.corrector.perception_readout.parameters()}
    assert e_ids.isdisjoint(r_ids)

    batch = _random_batch(model, batch=3, frames=5, seed=3)
    loss, parts = model.loss(batch)
    expected_keys = {
        "L_obs", "L_rdmreg", "L_rdmreg_slice", "L_rdmreg_axis",
        "L_prop", "L_dyn", "L_rep", "L_var", "L_roll_match", "L_roll_prop", "L_roll_obs",
        "d_dyn", "d_rep", "delta_K_norm", "e_l0", "e_hat_l0",
    }
    assert set(parts) == expected_keys
    assert 0.0 <= parts["e_l0"].item() <= 1.0 and 0.0 <= parts["e_hat_l0"].item() <= 1.0
    assert torch.allclose(
        parts["L_rdmreg"],
        parts["L_rdmreg_slice"] + model.cfg.rdmreg.axis_weight * parts["L_rdmreg_axis"],
        atol=1e-6,
    )

    w = model.cfg.loss
    hand_total = (
        w.l_prop * parts["L_prop"] + w.l_dyn * parts["L_dyn"] + w.l_rep * parts["L_rep"] + w.l_var * parts["L_var"]
        + w.l_roll_match * parts["L_roll_match"] + w.l_roll_prop * parts["L_roll_prop"]
        + w.l_obs * parts["L_obs"] + w.l_roll_obs * parts["L_roll_obs"] + w.l_rdmreg * parts["L_rdmreg"]
    )
    assert torch.allclose(loss, hand_total, atol=1e-6)

    # Last action is never used (nothing after frame T - 1 is predicted).
    batch2 = {**batch, "action": batch["action"].clone()}
    batch2["action"][:, -1] += 100.0
    torch.manual_seed(99)
    l1, _ = model.loss(batch)
    torch.manual_seed(99)
    l2, _ = model.loss(batch2)
    assert torch.allclose(l1, l2, atol=1e-6)

    # rollout_steps=0 disables Stage 2 cleanly; B=1 returns finite loss with L_rdmreg* == 0.
    m0 = _tiny_kwm_lp(seed=2, rollout_steps=0)
    _, p0 = m0.loss(batch)
    assert p0["L_roll_obs"].item() == 0.0 and p0["L_roll_match"].item() == 0.0 and p0["L_roll_prop"].item() == 0.0

    b1 = _random_batch(model, batch=1, frames=5, seed=4)
    l_b1, p_b1 = model.loss(b1)
    assert torch.isfinite(l_b1) and p_b1["L_var"].item() == 0.0
    assert p_b1["L_rdmreg"].item() == 0.0 and p_b1["L_rdmreg_slice"].item() == 0.0 and p_b1["L_rdmreg_axis"].item() == 0.0


def test_kwm_lp_gradients_wake_all_modules_and_flow_from_rollout_into_E():
    """Step-0 backward wakes E, H, D_prop, P.out_proj, C.out_proj, and R; live L_roll_obs alone also trains E."""
    model = _tiny_kwm_lp(seed=5)
    batch = _random_batch(model, batch=4, frames=5, seed=6)
    loss, _ = model.loss(batch)
    loss.backward()
    for name, mod in (
        ("target_encoder", model.target_encoder),
        ("obs_head", model.obs_head),
        ("proprio_readout", model.proprio_readout),
        ("predictor.out_proj", model.predictor.out_proj),
        ("corrector.out_proj", model.corrector.out_proj),
        ("perception_readout", model.corrector.perception_readout),
    ):
        grad_sum = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
        assert grad_sum > 0.0, f"expected non-zero step-0 gradient in {name}"

    # Verify Stage 2 L_roll_obs backpropagates into E (live e_open).
    model_roll = _tiny_kwm_lp(seed=7, wake_dynamics=True)
    model_roll.cfg.loss.l_prop = 0.0
    model_roll.cfg.loss.l_dyn = 0.0
    model_roll.cfg.loss.l_rep = 0.0
    model_roll.cfg.loss.l_var = 0.0
    model_roll.cfg.loss.l_roll_match = 0.0
    model_roll.cfg.loss.l_roll_prop = 0.0
    model_roll.cfg.loss.l_obs = 0.0
    model_roll.cfg.loss.l_rdmreg = 0.0
    model_roll.cfg.loss.l_roll_obs = 1.0
    model_roll.zero_grad(set_to_none=True)
    loss_r, _ = model_roll.loss(batch)
    loss_r.backward()
    e_grad = sum(p.grad.abs().sum().item() for p in model_roll.target_encoder.parameters() if p.grad is not None)
    assert e_grad > 0.0, "L_roll_obs must backpropagate into target_encoder E (live e_open)"


def test_kwm_lp_goal_cost_and_cem_planning(monkeypatch):
    """encode_goal / goal_cost combine visual target_dist + alpha * D_prop MSE, skip D_prop at alpha=0, and work in CEM."""
    model = _tiny_kwm_lp(seed=8, wake_dynamics=True).eval()
    obs_0 = {"visual": torch.randn(2, 1, 9, 8), "proprio": torch.randn(2, 1, 4)}
    obs_g = {"visual": torch.randn(2, 1, 9, 8), "proprio": torch.randn(2, 1, 4)}

    belief = model.init_belief(obs_0, generator=torch.Generator().manual_seed(0))
    goal = model.encode_goal(obs_g)
    assert isinstance(goal, LpGoal) and goal.target.shape == (2, 12) and goal.proprio.shape == (2, 4)
    expanded = goal.expand_one(1, 5)
    assert expanded.target.shape == (5, 12) and expanded.proprio.shape == (5, 4)
    selected = goal.select(torch.tensor([1, 0, 1]))
    assert selected.target.shape == (3, 12) and selected.proprio.shape == (3, 4)

    enc_g = model._encode_single_obs(obs_g)
    hand_vis = ((model.obs_head(belief.K).float() - model.target_encoder(enc_g["visual"]).float()) ** 2).mean(dim=-1)
    hand_prop = ((model.proprio_readout(K=belief.K).float() - enc_g["proprio"].float()) ** 2).mean(dim=-1)

    for alpha in (1.0, 2.5):
        cost = model.goal_cost(belief, goal, alpha=alpha)
        assert cost.shape == (2,) and torch.allclose(cost, hand_vis + alpha * hand_prop, atol=1e-6)

    with pytest.raises(ValueError, match="alpha"):
        model.goal_cost(belief, goal, alpha=-0.1)

    # alpha=0.0 matches visual target_dist alone and skips ProprioReadout completely.
    def _forbid_proprio(*args, **kwargs):
        raise AssertionError("proprio_readout must not run when alpha == 0.0")

    monkeypatch.setattr(model.proprio_readout, "forward", _forbid_proprio)
    cost_vis = model.goal_cost(belief, goal, alpha=0.0)
    assert cost_vis.shape == (2,) and torch.allclose(cost_vis, hand_vis, atol=1e-6)
    monkeypatch.undo()

    cem_cfg = BeliefCEMConfig(horizon=2, num_samples=8, topk=2, opt_steps=3, alpha=1.0)
    mu, hist = plan_belief_cem(model, belief, goal, cem_cfg, generator=torch.Generator().manual_seed(42))
    assert mu.shape == (2, 2, model.cfg.model_action_dim)
    assert len(hist) == 3 and hist[-1] <= hist[0] + 1e-6


def test_kwm_lp_configure_perf_and_checkpoint_round_trip(tmp_path, monkeypatch):
    """KWMLp compiles predictor, corrector, proprio_readout, target_encoder, and obs_head, and round-trips checkpoints."""
    model = _tiny_kwm_lp(seed=9)
    compiled: list[tuple[str, str]] = []
    for label, mod in (
        ("predictor", model.predictor.transformer),
        ("corrector", model.corrector.transformer),
        ("proprio_readout", model.proprio_readout.transformer),
        ("target_encoder", model.target_encoder.transformer),
        ("obs_head", model.obs_head.transformer),
    ):
        monkeypatch.setattr(mod, "compile", lambda mode="default", _l=label: compiled.append((_l, mode)))

    perf = ResolvedPerf(
        precision="fp32", attention="sdpa", compile=True, compile_mode="reduce-overhead",
        fused_optimizer=False, amp={"device_type": "cpu", "dtype": torch.bfloat16, "enabled": False},
    )
    model.configure_perf(perf)
    assert compiled == [
        ("predictor", "reduce-overhead"),
        ("corrector", "reduce-overhead"),
        ("proprio_readout", "reduce-overhead"),
        ("target_encoder", "reduce-overhead"),
        ("obs_head", "reduce-overhead"),
    ]

    opts = model.configure_optimizers()
    batch = _random_batch(model, batch=3, frames=5, seed=10)
    loss, _ = model.loss(batch)
    loss.backward()
    opts[0].step()

    ckpt = save_checkpoint(tmp_path, model, opts, epoch=1, step=1)
    reloaded = _tiny_kwm_lp(seed=99)
    reloaded_opts = reloaded.configure_optimizers()
    state = load_checkpoint(ckpt, reloaded, reloaded_opts)
    assert state.epoch == 1 and state.step == 1
    for (k1, v1), (k2, v2) in zip(model.trainable_state_dict().items(), reloaded.trainable_state_dict().items(), strict=True):
        assert k1 == k2 and torch.equal(v1, v2)


# -------------------------------------------------------- end-to-end


def test_kwm_lp_train_plot_plan_diagnostics_and_rollout_rejection(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """End-to-end kwm_lp: train -> plot (--logy) -> plan -> viz -> diagnostics (rectified + dense) -> rollout error."""
    from matplotlib.axes import Axes

    from kwm.eval import evaluate
    from kwm.plot import plot_runs
    from kwm.train import train

    # 1. Train a tiny kwm_lp run on fake Push-T videos.
    run_dir = tmp_path / "kwm_lp_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    train_cfg = compose_cfg("train", [
        "experiment=kwm_lp_pusht", f"data.root={fake_pusht}", "train.steps=3",
        "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
        "train.log_every=2", "train.tensorboard=false", "train.device=cpu", *TINY_KWM_LP,
    ])
    out = train(train_cfg)
    assert np.isfinite(out["total_loss"]) and np.isfinite(out["val_total_loss"])
    for key in ("L_obs", "L_rdmreg", "L_rdmreg_slice", "L_rdmreg_axis", "L_prop", "L_roll_prop", "L_roll_obs", "e_l0", "e_hat_l0"):
        assert key in out, f"missing logged key {key}"

    # 2. Training-curve plotting (with --logy) renders cleanly without log-scaling Target Sparsity.
    plot_path = plot_runs([run_dir], out=tmp_path / "curves.png", logy=True)
    assert plot_path.is_file() and plot_path.stat().st_size > 0

    # 3. Planning (suite=plan with planner=belief_cem) and suite=viz run end to end.
    plan_res = evaluate(compose_cfg("eval", [
        f"run={run_dir}", "planner=belief_cem", "suite=plan", "suite.n_goals=1",
        "suite.modes=[open_loop,mpc]", "suite.max_replans=1", "suite.chunks_per_replan=2",
        "suite.visualize=false", f"results_dir={tmp_path / 'plan_res'}", "device=cpu", *TINY_CEM,
    ]))
    assert plan_res["model"]["name"] == "kwm_lp"
    assert "open_loop" in plan_res and "mpc" in plan_res

    viz_res = evaluate(compose_cfg("eval", [
        f"run={run_dir}", "planner=belief_cem", "suite=viz", "suite.goal_index=0",
        "suite.modes=[open_loop]", f"results_dir={tmp_path / 'viz_res'}", "device=cpu", *TINY_CEM,
    ]))
    assert viz_res["open_loop"]["video"].endswith(".mp4")

    # 4. suite=diagnostics runs on kwm_lp, produces Lp + proprio metrics, pose probes (H=obs_head.n_heads), and 4 PNGs.
    bar_areas = []                                                            # total area of each bar chart drawn (only the e > 0 marginal)
    draw_bar = Axes.bar

    def _recording_bar(self, x, height, width, **kwargs):
        """The real Axes.bar, keeping the drawn area."""
        bar_areas.append(float(np.sum(height * width)))
        return draw_bar(self, x, height, width=width, **kwargs)

    monkeypatch.setattr(Axes, "bar", _recording_bar)
    diag_res = evaluate(compose_cfg("eval", [
        f"run={run_dir}", "suite=diagnostics", "suite.n_episodes=2", "suite.max_steps=6",
        "suite.open_loop_horizon=3", "suite.n_rollout_starts=2", "suite.probe_episodes=2",
        "suite.probe_attn_steps=10", "suite.visualize=true",
        f"results_dir={tmp_path / 'diag_res'}", "device=cpu",
    ]))
    assert diag_res["grounding_mode"] == "lp"
    assert bar_areas == [pytest.approx(diag_res["collapse"]["e_l0"], abs=0.02)]  # bars on the prior curve's scale (the top 0.5% is cut off)
    assert "L_obs_mean" in diag_res["closed_loop"] and "L_obs_post_mean" in diag_res["closed_loop"]
    assert "L_prop_mean" in diag_res["closed_loop"] and "L_prop_in_window" in diag_res["closed_loop"]["summary"]
    assert "obs_mse" in diag_res["open_loop"] and "persist_obs_mse" in diag_res["open_loop"]
    assert "proprio_mse" in diag_res["open_loop"] and "persist_proprio_mse" in diag_res["open_loop"]
    assert "e_l0" in diag_res["collapse"] and "e_hat_l0" in diag_res["collapse"] and "e_rankme" in diag_res["collapse"]
    assert diag_res["probes"]["cross_attn"]["n_heads"] == 2                   # tracks obs_head.n_heads
    assert set(diag_res["plots"]) == {"closed_loop", "open_loop", "collapse_and_probes", "lp_target_health"}
    for p in diag_res["plots"].values():
        assert (tmp_path / p if not p.startswith("/") else __import__("pathlib").Path(p)).is_file()

    # 5. Dense Gaussian ablation (prior=gaussian, rectify=false) also runs cleanly through diagnostics + plotting.
    dense_diag = evaluate(compose_cfg("eval", [
        "experiment=kwm_lp_pusht", f"data.root={fake_pusht}", "suite=diagnostics",
        "model.rdmreg.prior=gaussian", "model.rdmreg.rectify=false",
        "suite.n_episodes=1", "suite.max_steps=5", "suite.open_loop_horizon=2",
        "suite.n_rollout_starts=1", "suite.probe_episodes=0", "suite.visualize=true",
        f"results_dir={tmp_path / 'diag_dense'}", "device=cpu", *TINY_KWM_LP,
    ]))
    assert dense_diag["grounding_mode"] == "lp"
    assert "lp_target_health" in dense_diag["plots"]

    # 6. suite=rollout fails loudly with a clear hint on kwm_lp (no visual patch decoder).
    with pytest.raises(ValueError, match="missing.*decode.*suite=diagnostics"):
        evaluate(compose_cfg("eval", [
            f"run={run_dir}", "suite=rollout", "suite.n_episodes=1", "suite.probe_episodes=1",
            "suite.probe_dim=16", "suite.probe_steps=5", f"results_dir={tmp_path / 'roll_res'}", "device=cpu",
        ]))


def test_kwm_lp_detach_rollout_start_toggle_and_old_config_compat():
    """Default detach_rollout_start=False flows Stage-2 L_roll_obs gradients into C, True detaches C, and older configs load cleanly."""
    from dataclasses import replace

    # Default detach_rollout_start=False lets Stage 2 flow back through K_start into C (including K_0).
    live = _tiny_kwm_lp(seed=0, wake_dynamics=True, rollout_steps=2).eval()
    assert live.cfg.loss.detach_rollout_start is False and live.cfg.loss.l_rep == 0.02
    batch_live = _random_batch(live, batch=2, frames=5)
    batch_live["obs"]["proprio"] = batch_live["obs"]["proprio"].clone().requires_grad_(True)
    _, parts_live = live.loss(batch_live)
    g_live_c, g_live_prop = torch.autograd.grad(
        parts_live["L_roll_obs"], [live.corrector.out_proj.weight, batch_live["obs"]["proprio"]]
    )
    assert g_live_c.norm() > 0 and g_live_prop[:, 0].norm() > 0

    # Setting detach_rollout_start=True keeps C detached from Stage 2.
    det_cfg = replace(live.cfg, loss=replace(live.cfg.loss, detach_rollout_start=True))
    detached = KWMLp(det_cfg).eval()
    with torch.no_grad():
        nn.init.normal_(detached.predictor.out_proj.weight, std=0.1)
        nn.init.normal_(detached.corrector.out_proj.weight, std=0.1)
    batch = _random_batch(detached, batch=2, frames=5)
    _, parts_det = detached.loss(batch)
    g_det_c = torch.autograd.grad(
        parts_det["L_roll_obs"], detached.corrector.out_proj.weight, allow_unused=True
    )[0]
    assert g_det_c is None

    # Saved kwm_lp configs from before detach_rollout_start existed still load cleanly.
    reloaded = KWMLp.from_config({"load_encoder": False, "loss": {"l_obs": 1.0, "l_roll_obs": 0.5, "l_rep": 0.1}})
    assert reloaded.cfg.loss.l_rep == 0.1 and reloaded.cfg.loss.detach_rollout_start is False

