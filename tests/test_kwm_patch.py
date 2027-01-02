"""Tests for shared K-WM core (kwm/models/kwm_core) and patch-grounded K-WM (kwm/models/kwm_patch).

Everything runs offline on CPU with tiny dimensions so no DINOv2 weights are
downloaded.
"""

from __future__ import annotations

import math

import pytest
import torch
from omegaconf.errors import ConfigKeyError, ValidationError

from kwm.models.kwm_core import (
    CoreLossConfig,
    Corrector,
    CorrectorConfig,
    DinoV2Encoder,
    K_NORMS,
    KWMBase,
    KWMCoreConfig,
    K_coord_scale,
    K_dist_tau,
    K_noise_sigma,
    K_var_gamma,
    PerceptionConfig,
    PerceptionReadout,
    Predictor,
    PredictorConfig,
    Vec2TokensEmbedding,
    make_K_norm,
    mark_cudagraph_step,
)
from kwm.models.kwm_patch import (
    Decoder,
    DecoderConfig,
    KWMPatch,
    KWMPatchConfig,
    PatchLossConfig,
    ProprioReadout,
    ProprioReadoutConfig,
)

from .conftest import FakeDino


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


def test_k_noise_sigma_scales_with_norm_and_validates():
    """K_noise_sigma scales by 1/sqrt(d_K) for sphericalnorm so angular perturbation matches rmsnorm."""
    d_K = 16
    assert K_noise_sigma(0.1, "rmsnorm", d_K) == pytest.approx(0.1)
    assert K_noise_sigma(0.1, "layernorm", d_K) == pytest.approx(0.1)
    assert K_noise_sigma(0.1, "sphericalnorm", d_K) == pytest.approx(0.1 / math.sqrt(d_K))
    for name in K_NORMS:
        assert K_noise_sigma(0.0, name, d_K) == 0.0

    # Same noise_scale + same eps gives the exact same angular perturbation on rmsnorm and sphericalnorm.
    torch.manual_seed(0)
    raw = torch.randn(2, 5, d_K)
    eps = torch.randn_like(raw)
    k_rms = make_K_norm("rmsnorm", d_K)(raw)
    k_sph = make_K_norm("sphericalnorm", d_K)(raw)
    out_rms = make_K_norm("rmsnorm", d_K)(k_rms + K_noise_sigma(0.1, "rmsnorm", d_K) * eps)
    out_sph = make_K_norm("sphericalnorm", d_K)(k_sph + K_noise_sigma(0.1, "sphericalnorm", d_K) * eps)
    assert torch.allclose(out_sph, out_rms / math.sqrt(d_K), atol=1e-5)

    with pytest.raises(ValueError, match="noise_scale"):
        K_noise_sigma(-0.01, "rmsnorm", d_K)
    with pytest.raises(ValueError, match="d_K"):
        K_noise_sigma(0.05, "rmsnorm", 0)
    with pytest.raises(ValueError, match="norm must be one of"):
        K_noise_sigma(0.05, "batchnorm", d_K)


def test_k_var_gamma_and_k_dist_tau_scale_with_norm_and_loss_matches():
    """gamma_var scales linearly and tau quadratically with K_coord_scale so sphericalnorm matches rmsnorm."""
    d_K = 16
    assert K_coord_scale("rmsnorm", d_K) == 1.0
    assert K_coord_scale("layernorm", d_K) == 1.0
    assert K_coord_scale("sphericalnorm", d_K) == pytest.approx(1.0 / math.sqrt(d_K))
    assert K_var_gamma(0.5, "rmsnorm", d_K) == pytest.approx(0.5)
    assert K_var_gamma(0.5, "sphericalnorm", d_K) == pytest.approx(0.5 / math.sqrt(d_K))
    assert K_dist_tau(0.05, "rmsnorm", d_K) == pytest.approx(0.05)
    assert K_dist_tau(0.05, "sphericalnorm", d_K) == pytest.approx(0.05 / d_K)

    # In KWMPatch, zero-initialized P/C give d_dyn == d_rep == 0, so L_dyn/L_rep hit the scaled tau floor,
    # and var_floor triggers identically at the same normalized batch dispersion under rmsnorm vs. sphericalnorm.
    base_kw = dict(
        load_encoder=False, n_K=4, d_K=d_K, init_belief_steps=1, n_patches=9, visual_dim=8, proprio_dim=4,
        perception={"d_obs": 16, "n_glob": 2, "n_heads": 2, "d_pos": 8, "n_proprio": 2},
        predictor={"n_A": 2, "depth": 1, "n_heads": 2, "noise_scale": 0.0},
        corrector={"depth": 1, "n_heads": 2, "noise_scale": 0.0},
        proprio_readout={"d_prop": 16, "depth": 1, "n_heads": 2},
        decoder={"d_dec": 16, "depth": 1, "n_heads": 2, "d_pos": 8},
        loss={"window_len": 4, "rollout_steps": 1, "n_rec_patches": 4, "tau": 0.08, "gamma_var": 0.8},
    )
    m_rms = KWMPatch.from_config({**base_kw, "K_norm": "rmsnorm"})
    m_sph = KWMPatch.from_config({**base_kw, "K_norm": "sphericalnorm"})

    torch.manual_seed(0)
    raw = torch.randn(4, 3, 5, d_K) * 0.2                          # small dispersion so floor is active
    k_rms = make_K_norm("rmsnorm", d_K)(raw)
    k_sph = make_K_norm("sphericalnorm", d_K)(raw)
    v_rms = m_rms.var_floor(k_rms)
    v_sph = m_sph.var_floor(k_sph)
    assert v_rms.item() > 0.0
    assert torch.allclose(v_sph, v_rms / math.sqrt(d_K), atol=1e-5)

    batch = _random_batch(m_rms, batch=2, frames=4)
    _, p_rms = m_rms.loss(batch)
    _, p_sph = m_sph.loss(batch)
    assert p_rms["L_dyn"].item() == pytest.approx(0.08, abs=1e-6)
    assert p_rms["L_rep"].item() == pytest.approx(0.08, abs=1e-6)
    assert p_sph["L_dyn"].item() == pytest.approx(0.08 / d_K, abs=1e-6)
    assert p_sph["L_rep"].item() == pytest.approx(0.08 / d_K, abs=1e-6)

    assert K_var_gamma(0.0, "sphericalnorm", d_K) == 0.0
    assert K_dist_tau(0.0, "sphericalnorm", d_K) == 0.0
    with pytest.raises(ValueError, match="gamma_var"):
        K_var_gamma(-0.01, "rmsnorm", d_K)
    with pytest.raises(ValueError, match="tau"):
        K_dist_tau(-0.01, "rmsnorm", d_K)


def test_mark_cudagraph_step_fires_only_on_compiled_modules(monkeypatch):
    """mark_cudagraph_step marks CUDA Graph step boundaries before compiled transformers and skips uncompiled ones."""
    calls = 0

    def fake_mark():
        nonlocal calls
        calls += 1

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", fake_mark)
    model = _tiny_kwm_patch()
    batch = _random_batch(model, batch=2, frames=3)

    # Uncompiled modules never trigger cudagraph_mark_step_begin.
    model.loss(batch)
    assert calls == 0

    # Simulate torch.compile() on each submodule transformer via _compiled_call_impl and verify step marking fires.
    for mod in (model.predictor.transformer, model.corrector.transformer,
                model.proprio_readout.transformer, model.decoder.transformer):
        monkeypatch.setattr(mod, "_compiled_call_impl", mod._call_impl)
    mark_cudagraph_step(model.predictor.transformer)
    assert calls == 1
    calls = 0
    model.loss(batch)
    assert calls > 0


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


def test_kwm_patch_builds_predictor_with_chunked_action_dim():
    """KWMPatch wires Predictor with model_action_dim (action_dim * frameskip = 10 on Push-T)."""
    cfg = KWMPatchConfig(
        load_encoder=False, n_K=8, d_K=32,
        perception=PerceptionConfig(d_obs=32, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=2, n_heads=4),
        corrector=CorrectorConfig(depth=2, n_heads=4),
        proprio_readout=ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2),
    )
    model = KWMPatch(cfg)
    K = torch.randn(2, cfg.n_K, cfg.d_K)
    a = torch.randn(2, cfg.model_action_dim)                       # (2, 10): chunked Push-T action
    K_hat = model.predictor(K, a)
    assert K_hat.shape == (2, cfg.n_K, cfg.d_K)


# ---------------------------------------------------------------- corrector


def _tiny_corrector(norm: str = "rmsnorm", n_glob: int = 2, depth: int = 2) -> Corrector:
    """Build a small CPU-friendly Corrector (3 x 3 visual grid, d_K = 16)."""
    return Corrector(
        d_obs=16, n_glob=n_glob, d_K=16, n_heads_perception=4,
        n_patches=9, d_pos=8, d_viz=12, n_proprio=2, d_proprio=4,
        depth=depth, n_heads_corrector=4, norm=norm,
    )


def _random_obs(batch: int = 2, n_patches: int = 9, d_viz: int = 12, d_proprio: int = 4) -> dict[str, torch.Tensor]:
    """Random single-frame observation dict matching _tiny_corrector's sizes."""
    return {
        "visual": torch.randn(batch, n_patches, d_viz),
        "proprio": torch.randn(batch, d_proprio),
    }


@pytest.mark.parametrize("norm", K_NORMS)
def test_corrector_starts_as_identity_on_normalized_k(norm):
    """Zero-initialized out_proj makes a fresh Corrector return delta_K=0 and K unchanged for any obs."""
    torch.manual_seed(0)
    corr = _tiny_corrector(norm=norm)
    k_norm = make_K_norm(name=norm, d_K=16)
    K = k_norm(torch.randn(2, 6, 16))                              # already on K's normalized manifold
    obs1, obs2 = _random_obs(), _random_obs()

    K_next1, delta1, z1 = corr(K, obs1)
    K_next2, delta2, _ = corr(K, obs2)
    assert K_next1.shape == K.shape and delta1.shape == K.shape
    assert torch.equal(delta1, torch.zeros_like(K))                # exact zero before training
    assert torch.allclose(K_next1, K, atol=1e-5)                   # norm(K + 0) == K
    assert torch.allclose(K_next1, K_next2, atol=1e-5)             # observation has no effect before training
    assert z1["z_obs"].shape == K.shape
    assert z1["z_glob"].shape == (2, 2, 16)
    assert z1["attn"] is None


def test_corrector_is_permutation_equivariant_and_uses_both_modalities():
    """Permuting K permutes K_next, delta_K and z_obs identically while leaving z_glob invariant."""
    torch.manual_seed(0)
    corr = _tiny_corrector().eval()
    # Non-zero out_proj weights so delta_K is active (simulating a trained corrector).
    torch.nn.init.normal_(corr.out_proj.weight, std=0.1)
    torch.nn.init.normal_(corr.out_proj.bias, std=0.1)

    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    obs = _random_obs()
    perm = torch.tensor([4, 0, 5, 2, 1, 3])                        # arbitrary permutation of the 6 tokens

    K_next, delta_K, z = corr(K, obs)
    K_next_perm, delta_perm, z_perm = corr(K[:, perm], obs)
    assert torch.allclose(K_next_perm, K_next[:, perm], atol=1e-5)
    assert torch.allclose(delta_perm, delta_K[:, perm], atol=1e-5)
    assert torch.allclose(z_perm["z_obs"], z["z_obs"][:, perm], atol=1e-5)
    assert torch.allclose(z_perm["z_glob"], z["z_glob"], atol=1e-5)  # global queries do not depend on K's order

    # Changing either visual or proprio tokens alone changes the correction.
    obs_vis = {"visual": obs["visual"] + 2.0, "proprio": obs["proprio"]}
    obs_prop = {"visual": obs["visual"], "proprio": obs["proprio"] + 2.0}
    assert not torch.allclose(K_next, corr(K, obs_vis)[0])
    assert not torch.allclose(K_next, corr(K, obs_prop)[0])


def test_corrector_gradients_wake_up_after_first_step():
    """Step 0 updates out_proj; from step 1 onward state-loss gradients reach the whole corrector stack."""
    torch.manual_seed(0)
    corr = _tiny_corrector()
    opt = torch.optim.AdamW(corr.parameters(), lr=1e-2)
    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    obs = _random_obs()
    target = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))

    # Step 0 (state loss only): out_proj gets gradients; upstream weights start at zero grad.
    opt.zero_grad()
    K_next, _, _ = corr(K, obs)
    ((K_next - target) ** 2).mean().backward()
    assert corr.out_proj.weight.grad.abs().sum() > 0
    assert corr.out_proj.bias.grad.abs().sum() > 0
    assert corr.pair_proj.weight.grad.abs().sum() == 0
    assert corr.glob_emb.grad.abs().sum() == 0
    assert corr.perception_readout.visual_embedding.viz_proj.weight.grad.abs().sum() == 0
    opt.step()

    # Step 1: out_proj is now non-zero, so state-loss gradients flow through every stage.
    opt.zero_grad()
    K_next, _, _ = corr(K, obs)
    ((K_next - target) ** 2).mean().backward()
    assert corr.pair_proj.weight.grad.abs().sum() > 0
    assert corr.glob_emb.grad.abs().sum() > 0
    assert corr.transformer.blocks[0].attention.to_q.weight.grad.abs().sum() > 0
    assert corr.perception_readout.visual_embedding.viz_proj.weight.grad.abs().sum() > 0
    assert corr.perception_readout.proprio_embedding.vec_proj_stacked.weight.grad.abs().sum() > 0

    # A direct loss on z (like L_var) reaches perception_readout even on a fresh zero-init Corrector.
    fresh = _tiny_corrector()
    _, _, z = fresh(K, obs)
    (z["z_obs"].pow(2).mean() + z["z_glob"].pow(2).mean()).backward()
    assert fresh.perception_readout.visual_embedding.viz_proj.weight.grad.abs().sum() > 0
    assert fresh.perception_readout.x_q_glob.grad.abs().sum() > 0


def test_corrector_return_attn_matches_sdpa_and_sums_to_one():
    """Explicit attention (return_attn=True) matches SDPA numerically and returns valid softmax weights."""
    torch.manual_seed(0)
    corr = _tiny_corrector().eval()
    torch.nn.init.normal_(corr.out_proj.weight, std=0.1)
    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    obs = _random_obs()

    K_sdpa, delta_sdpa, z_sdpa = corr(K, obs, return_attn=False)
    K_expl, delta_expl, z_expl = corr(K, obs, return_attn=True)

    assert torch.allclose(K_sdpa, K_expl, atol=1e-5)
    assert torch.allclose(delta_sdpa, delta_expl, atol=1e-5)
    assert torch.allclose(z_sdpa["z_obs"], z_expl["z_obs"], atol=1e-5)
    assert torch.allclose(z_sdpa["z_glob"], z_expl["z_glob"], atol=1e-5)

    attn = z_expl["attn"]
    assert attn is not None
    assert attn.shape == (2, 4, 6 + 2, 9 + 2)                      # (B, n_heads, n_K + n_glob, n_patches + n_proprio)
    assert (attn >= 0).all()
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 8), atol=1e-5)


def test_corrector_and_perception_validate_args_shapes_and_allow_zero_glob():
    """Bad constructor counts and wrong-rank inputs raise ValueError, while n_glob=0 is supported."""
    with pytest.raises(ValueError, match="depth"):
        _tiny_corrector(depth=0)
    with pytest.raises(ValueError, match="n_glob"):
        _tiny_corrector(n_glob=-1)
    with pytest.raises(ValueError, match="n_glob"):
        PerceptionReadout(d_obs=16, n_glob=-1, d_K=16, n_heads=4,
                          n_patches=9, d_pos=8, d_viz=12, n_proprio=2, d_proprio=4, norm="rmsnorm")

    # n_glob=0 ablation runs cleanly with empty z_glob.
    corr0 = _tiny_corrector(n_glob=0)
    K = torch.randn(2, 6, 16)
    obs = _random_obs()
    K_next, delta_K, z = corr0(K, obs)
    assert K_next.shape == K.shape and delta_K.shape == K.shape
    assert z["z_glob"].shape == (2, 0, 16)

    corr = _tiny_corrector()
    with pytest.raises(ValueError, match="3D K"):
        corr(K[:, 0], obs)                                         # missing token axis
    with pytest.raises(ValueError, match="3D K"):
        corr.perception_readout(K[:, 0], obs)                      # direct PerceptionReadout call also checks
    with pytest.raises(ValueError, match="3D visual"):
        corr(K, {"visual": obs["visual"][:, None], "proprio": obs["proprio"]})   # accidental (B, 1, P, D) time slice
    with pytest.raises(ValueError, match="2D input"):
        corr(K, {"visual": obs["visual"], "proprio": obs["proprio"][:, None]})   # accidental (B, 1, d_proprio) slice


def test_kwm_patch_wires_corrector_from_config():
    """KWMPatch builds Corrector from KWMPatchConfig and keeps corrector weights in trainable_state_dict."""
    cfg = KWMPatchConfig(
        load_encoder=False, n_K=8, d_K=32, n_patches=16, visual_dim=24, proprio_dim=4,
        perception=PerceptionConfig(d_obs=32, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=2, n_heads=4),
        corrector=CorrectorConfig(depth=2, n_heads=4),
        proprio_readout=ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2),
        loss=PatchLossConfig(n_rec_patches=4),
    )
    model = KWMPatch(cfg)
    K = torch.randn(2, cfg.n_K, cfg.d_K)
    obs = {
        "visual": torch.randn(2, cfg.n_patches, cfg.visual_dim),
        "proprio": torch.randn(2, cfg.proprio_dim),
    }
    K_next, delta_K, z = model.corrector(K, obs, return_attn=True)
    assert K_next.shape == (2, cfg.n_K, cfg.d_K)
    assert delta_K.shape == (2, cfg.n_K, cfg.d_K)
    assert z["attn"].shape == (2, cfg.perception.n_heads, cfg.n_K + cfg.perception.n_glob,
                               cfg.n_patches + cfg.perception.n_proprio)
    assert any(k.startswith("corrector.") for k in model.trainable_state_dict())


# ---------------------------------------------------------- proprio readout


def _tiny_proprio_readout(d_prop: int = 20, d_K: int = 16, depth: int = 1,
                          n_heads: int = 4, d_proprio: int = 4) -> ProprioReadout:
    """Build a small CPU-friendly standalone ProprioReadout."""
    return ProprioReadout(d_prop=d_prop, depth=depth, n_heads=n_heads, d_K=d_K, d_proprio=d_proprio)


def test_proprio_readout_shapes_invariance_gradients_and_validation():
    """ProprioReadout is permutation-invariant over K, sends gradients everywhere, and rejects bad inputs."""
    torch.manual_seed(0)
    head = _tiny_proprio_readout(d_prop=20, d_K=16, n_heads=4).eval()  # d_prop != d_K exercises cross-width attention
    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(3, 6, 16))
    perm = torch.tensor([4, 0, 5, 2, 1, 3])

    out = head(K)
    assert out.shape == (3, 4)                                         # 2D (B, d_proprio), matching single-frame obs["proprio"]
    assert torch.allclose(head(K[:, perm]), out, atol=1e-5)            # permutation-invariant over K
    K_other = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(3, 6, 16))
    assert not torch.allclose(head(K_other), out)                      # genuinely depends on K

    # Gradients reach K, learned query, transformer, and output head.
    head = _tiny_proprio_readout()
    K_grad = torch.randn(2, 6, 16, requires_grad=True)
    head(K_grad).pow(2).mean().backward()
    assert K_grad.grad is not None and K_grad.grad.abs().sum() > 0
    assert head.query.grad.abs().sum() > 0
    assert head.transformer.blocks[0].attention.to_q.weight.grad.abs().sum() > 0
    assert head.head.weight.grad.abs().sum() > 0

    # Bad constructor values and wrong-rank inputs raise ValueError loudly.
    with pytest.raises(ValueError, match="depth"):
        _tiny_proprio_readout(depth=0)
    with pytest.raises(ValueError, match="divisible"):
        _tiny_proprio_readout(d_prop=18, n_heads=4)
    with pytest.raises(ValueError, match="3D K"):
        head(K[:, 0])                                                  # missing token axis


# ------------------------------------------------------------------ decoder


def _tiny_decoder(d_dec: int = 16, d_K: int = 16, depth: int = 2, n_heads: int = 4,
                  n_patches: int = 9, d_pos: int = 8, d_viz: int = 12) -> Decoder:
    """Build a small CPU-friendly vision-only Decoder (3 x 3 visual grid)."""
    return Decoder(
        d_dec=d_dec, depth=depth, n_heads=n_heads, d_K=d_K,
        n_patches=n_patches, d_pos=d_pos, d_viz=d_viz,
    )


def test_decoder_output_shapes_and_patch_subsampling_match_full_decode():
    """Full and subsampled visual decodes (1D and 2D patch_idx) match exactly for B > 1 and d_dec != d_K."""
    torch.manual_seed(0)
    dec = _tiny_decoder(d_dec=20, d_K=16, n_heads=4).eval()        # d_dec != d_K exercises cross-width attention
    K = torch.randn(3, 6, 16)                                      # B = 3 > 1 ensures query batch expansion works

    full = dec(K)
    assert full.shape == (3, 9, 12)                                # (B, n_patches, d_viz)

    # 1D patch_idx: shared subset across the batch (e.g. planning cost).
    idx_1d = torch.tensor([0, 4, 8])
    sub_1d = dec(K, patch_idx=idx_1d)
    assert sub_1d.shape == (3, 3, 12)
    assert torch.allclose(sub_1d, full[:, idx_1d], atol=1e-5)

    # 2D patch_idx: per-example subset across the batch (e.g. random or change-weighted L_rec_viz).
    idx_2d = torch.tensor([[0, 2, 5], [8, 1, 3], [4, 4, 7]])
    sub_2d = dec(K, patch_idx=idx_2d)
    assert sub_2d.shape == (3, 3, 12)
    expected_2d = torch.stack([full[b, idx_2d[b]] for b in range(3)], dim=0)
    assert torch.allclose(sub_2d, expected_2d, atol=1e-5)


def test_decoder_is_permutation_invariant_over_k():
    """Permuting K's tokens leaves decoded visual patches unchanged, while changing K changes them."""
    torch.manual_seed(0)
    dec = _tiny_decoder().eval()
    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    perm = torch.tensor([4, 0, 5, 2, 1, 3])                        # arbitrary permutation of the 6 tokens

    out = dec(K)
    out_perm = dec(K[:, perm])
    assert torch.allclose(out_perm, out, atol=1e-5)

    # A genuinely different K (not a constant scalar shift, which pre-LayerNorm cancels) changes the output.
    K_other = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    assert not torch.allclose(dec(K_other), out)


def test_decoder_gradients_reach_k_and_all_parameters():
    """Visual reconstruction loss backpropagates into K, query embeddings, transformer and visual head."""
    torch.manual_seed(0)
    dec = _tiny_decoder()
    K = torch.randn(2, 6, 16, requires_grad=True)

    out = dec(K)
    out.pow(2).mean().backward()

    assert K.grad is not None and K.grad.abs().sum() > 0
    assert dec.visual_emb.pos_proj.weight.grad.abs().sum() > 0
    assert dec.visual_emb.mod_emb.grad.abs().sum() > 0
    assert dec.transformer.blocks[0].attention.to_q.weight.grad.abs().sum() > 0
    assert dec.transformer.blocks[0].attention.to_kv.weight.grad.abs().sum() > 0
    assert dec.visual_head.weight.grad.abs().sum() > 0


def test_decoder_rejects_invalid_args_and_shapes():
    """Bad constructor values and wrong-rank inputs raise ValueError loudly."""
    with pytest.raises(ValueError, match="depth"):
        _tiny_decoder(depth=0)
    with pytest.raises(ValueError, match="divisible"):
        _tiny_decoder(d_dec=18, n_heads=4)
    with pytest.raises(ValueError, match="square"):
        _tiny_decoder(n_patches=10)
    with pytest.raises(ValueError, match="divisible by 4"):
        _tiny_decoder(d_pos=6)

    dec = _tiny_decoder()
    K = torch.randn(2, 6, 16)
    with pytest.raises(ValueError, match="3D K"):
        dec(K[:, 0])                                               # missing token axis
    with pytest.raises(ValueError, match="patch_idx"):
        dec(K, patch_idx=torch.zeros(2, 2, 2, dtype=torch.long))   # 3D patch_idx is invalid
    with pytest.raises(ValueError, match="batch size"):
        dec(K, patch_idx=torch.zeros(3, 4, dtype=torch.long))      # batch 3 != K's batch 2


def test_kwm_patch_wires_decoder_and_proprio_readout_from_config():
    """KWMPatch builds visual Decoder and ProprioReadout and keeps both in trainable_state_dict."""
    cfg = KWMPatchConfig(
        load_encoder=False, n_K=8, d_K=32, n_patches=16, visual_dim=24, proprio_dim=4,
        perception=PerceptionConfig(d_obs=32, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=2, n_heads=4),
        corrector=CorrectorConfig(depth=2, n_heads=4),
        proprio_readout=ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2),
        decoder=DecoderConfig(d_dec=24, depth=2, n_heads=4, d_pos=8),
        loss=PatchLossConfig(n_rec_patches=4),
    )
    model = KWMPatch(cfg)
    K = torch.randn(2, cfg.n_K, cfg.d_K)
    assert model.decoder(K).shape == (2, cfg.n_patches, cfg.visual_dim)
    assert model.proprio_readout(K).shape == (2, cfg.proprio_dim)
    state_keys = model.trainable_state_dict()
    assert any(k.startswith("decoder.") for k in state_keys)
    assert any(k.startswith("proprio_readout.") for k in state_keys)


# ------------------------------------------------------------------- config


def test_kwm_patch_from_config_merges_nested_subconfigs_and_validates():
    """from_config reconstructs nested dataclasses from partial dicts and rejects unknown keys or bad types."""
    model = KWMPatch.from_config({
        "load_encoder": False,
        "n_K": 6,
        "d_K": 32,
        "perception": {"d_obs": 32, "n_glob": 3, "n_heads": 4, "d_pos": 8},
        "predictor": {"depth": 2, "n_heads": 4},
        "corrector": {"depth": 3, "n_heads": 4},
        "proprio_readout": {"d_prop": 24, "depth": 2, "n_heads": 4},
        "decoder": {"d_dec": 32, "depth": 1, "n_heads": 4, "d_pos": 8},
        "loss": {"window_len": 7, "rollout_steps": 2, "n_rec_patches": 8},
    })
    assert isinstance(model.cfg.perception, PerceptionConfig)
    assert isinstance(model.cfg.predictor, PredictorConfig)
    assert isinstance(model.cfg.corrector, CorrectorConfig)
    assert isinstance(model.cfg.proprio_readout, ProprioReadoutConfig)
    assert isinstance(model.cfg.decoder, DecoderConfig)
    assert isinstance(model.cfg.loss, PatchLossConfig)
    assert isinstance(model.cfg.loss, CoreLossConfig)
    # Overridden nested fields take effect while omitted ones keep their dataclass defaults.
    assert len(model.predictor.transformer.blocks) == 2
    assert len(model.corrector.transformer.blocks) == 3
    assert len(model.proprio_readout.transformer.blocks) == 2
    assert len(model.decoder.transformer.blocks) == 1
    assert model.cfg.perception.n_proprio == PerceptionConfig().n_proprio
    assert model.cfg.predictor.n_A == PredictorConfig().n_A
    assert model.cfg.corrector.hidden_ratio == CorrectorConfig().hidden_ratio
    assert model.cfg.proprio_readout.hidden_ratio == ProprioReadoutConfig().hidden_ratio
    assert model.cfg.decoder.hidden_ratio == DecoderConfig().hidden_ratio
    assert (model.cfg.loss.window_len, model.cfg.loss.rollout_steps, model.cfg.loss.n_rec_patches) == (7, 2, 8)
    assert model.cfg.loss.tau == PatchLossConfig().tau

    # Separate default configs must not share mutable sub-config instances.
    cfg_a, cfg_b = KWMPatchConfig(), KWMPatchConfig()
    assert cfg_a.predictor is not cfg_b.predictor
    assert cfg_a.corrector is not cfg_b.corrector
    assert cfg_a.perception is not cfg_b.perception
    assert cfg_a.proprio_readout is not cfg_b.proprio_readout
    assert cfg_a.decoder is not cfg_b.decoder
    assert cfg_a.loss is not cfg_b.loss

    # Unknown nested keys (including inherited and subclass loss fields) and wrong types fail loudly.
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "predictor": {"dpeth": 2}})
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "proprio_readout": {"dpeth": 2}})
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "decoder": {"dpeth": 2}})
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "loss": {"taw": 0.01}})
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "loss": {"l_rec_proprio": 1.0}})   # replaced by l_prop
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "loss": {"l_rdmreg": 0.1}})        # non-patch loss key must fail
    with pytest.raises(ConfigKeyError):
        KWMPatch.from_config({"load_encoder": False, "depth_predictor": 2})
    with pytest.raises(ValidationError):
        KWMPatch.from_config({"load_encoder": False, "corrector": {"depth": "lots"}})
    with pytest.raises(ValidationError):
        KWMPatch.from_config({"load_encoder": False, "proprio_readout": {"depth": "lots"}})
    with pytest.raises(ValidationError):
        KWMPatch.from_config({"load_encoder": False, "decoder": {"depth": "lots"}})
    with pytest.raises(ValidationError):
        KWMPatch.from_config({"load_encoder": False, "loss": {"window_len": "long"}})


@pytest.mark.parametrize("bad_loss", [
    {"window_len": 1},
    {"n_rec_patches": 0},
    {"rollout_steps": -1},
    {"window_len": 4, "rollout_steps": 4},
    {"rollout_stride": 0},
    {"tau": -0.1},
    {"gamma_var": -0.1},
    {"l_pred_viz": -0.1},
    {"l_rec_viz": -0.1},
    {"l_init_rec_viz": -0.1},
    {"l_roll_rec_viz": -0.1},
])
def test_loss_config_rejects_invalid_settings(bad_loss):
    """Invalid PatchLossConfig counts and floors fail loudly at construction."""
    with pytest.raises(ValueError):
        PatchLossConfig(**bad_loss)


def test_kwm_patch_config_rejects_invalid_counts_and_patch_mismatch():
    """KWMPatchConfig rejects n_K < 1, init_belief_steps < 1, and n_rec_patches > n_patches."""
    with pytest.raises(ValueError, match="n_K"):
        KWMPatchConfig(n_K=0)
    with pytest.raises(ValueError, match="init_belief_steps"):
        KWMPatchConfig(init_belief_steps=0)
    with pytest.raises(ValueError, match="n_rec_patches"):
        KWMPatchConfig(n_patches=9, loss=PatchLossConfig(n_rec_patches=10))


# ------------------------------------------------------------- model & loss


def _tiny_kwm_patch(*, norm: str = "rmsnorm", n_patches: int = 9, visual_dim: int = 8,
                    window_len: int = 5, rollout_steps: int = 2, n_rec_patches: int = 4,
                    tau: float = 0.01, encoder: torch.nn.Module | None = None,
                    active_heads: bool = True, **loss_overrides) -> KWMPatch:
    """Build a small CPU-friendly KWMPatch; optionally initialize out_proj weights away from zero."""
    torch.manual_seed(0)
    cfg = KWMPatchConfig(
        load_encoder=False, n_K=4, d_K=16, K_norm=norm, init_belief_steps=2,
        n_patches=n_patches, visual_dim=visual_dim, proprio_dim=4,
        perception=PerceptionConfig(d_obs=16, n_glob=2, n_heads=2, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=1, n_heads=2),
        corrector=CorrectorConfig(depth=1, n_heads=2),
        proprio_readout=ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2),
        decoder=DecoderConfig(d_dec=16, depth=1, n_heads=2, d_pos=8),
        loss=PatchLossConfig(window_len=window_len, rollout_steps=rollout_steps,
                             n_rec_patches=n_rec_patches, tau=tau, **loss_overrides),
    )
    model = KWMPatch(cfg, encoder=encoder)
    if active_heads:                                               # simulate a trained model so P and C move K
        torch.nn.init.normal_(model.predictor.out_proj.weight, std=0.1)
        torch.nn.init.normal_(model.corrector.out_proj.weight, std=0.1)
    return model


def _random_batch(model: KWMPatch, batch: int = 2, frames: int = 5) -> dict:
    """Random cached-token training window matching ``model``'s sizes."""
    return {
        "obs": {
            "visual": torch.randn(batch, frames, model.cfg.n_patches, model.cfg.visual_dim),
            "proprio": torch.randn(batch, frames, model.cfg.proprio_dim),
        },
        "action": torch.randn(batch, frames, model.cfg.model_action_dim),
    }


def test_kwm_patch_belief_adapter_open_loop_and_diagnostics():
    """Belief adapter supports generator reproducibility, batch helpers, patch_idx decode, diagnostics and matches open_loop_rollout."""
    model = _tiny_kwm_patch(norm="sphericalnorm").eval()
    obs_0 = {"visual": torch.randn(3, 1, 9, 8), "proprio": torch.randn(3, 1, 4)}
    obs_1 = {"visual": torch.randn(3, 1, 9, 8), "proprio": torch.randn(3, 1, 4)}

    # Same generator produces the exact same K_0 on the unit sphere (sphericalnorm).
    b0 = model.init_belief(obs_0, generator=torch.Generator().manual_seed(7))
    b0_same = model.init_belief(obs_0, generator=torch.Generator().manual_seed(7))
    assert torch.equal(b0.K, b0_same.K)
    assert torch.allclose(b0.K.norm(dim=-1), torch.ones(3, 4), atol=1e-5)

    # Belief batch helpers: len, expand_one (zero-copy view), and select.
    assert len(b0) == 3
    exp = b0.expand_one(1, 5)
    assert len(exp) == 5 and torch.equal(exp.K[0], b0.K[1]) and torch.equal(exp.K[4], b0.K[1])
    sel = b0.select(torch.tensor([2, 0, 2]))
    assert len(sel) == 3 and torch.equal(sel.K[0], b0.K[2]) and torch.equal(sel.K[1], b0.K[0])

    # open_loop_rollout matches step-by-step predict(belief, action).
    actions = torch.randn(3, 4, model.cfg.model_action_dim)
    rolled = model.open_loop_rollout(b0.K, actions)
    b = b0
    for step in range(4):
        b = model.predict(b, actions[:, step])
        assert torch.allclose(rolled[:, step], b.K, atol=1e-6)

    # correct defaults to lean (empty extras), and records diagnostics/attn on demand.
    b_lean = model.correct(b, obs_1)
    assert b_lean.extras == {}
    b_diag = model.correct(b, obs_1, record_diagnostics=True)
    assert torch.allclose(b_diag.K, b_lean.K, atol=1e-6)
    assert set(b_diag.extras) == {"delta_K", "z_obs", "z_glob", "attn"}
    assert b_diag.extras["delta_K"].shape == b.K.shape and b_diag.extras["attn"] is None
    b_attn = model.correct(b, obs_1, return_attn=True)
    assert torch.allclose(b_attn.K, b_lean.K, atol=1e-5)
    assert b_attn.extras["attn"].shape == (3, 2, 4 + 2, 9 + 2)

    # decode combines visual Decoder (D_vis) and ProprioReadout (D_prop); supports full, 1D and 2D patch_idx.
    full = model.decode(b_lean)
    idx_1d = torch.tensor([0, 4, 8])
    sub_1d = model.decode(b_lean, patch_idx=idx_1d)
    assert torch.allclose(sub_1d["visual"], full["visual"][:, idx_1d], atol=1e-5)
    assert torch.allclose(sub_1d["proprio"], full["proprio"], atol=1e-5)
    idx_2d = torch.tensor([[0, 2], [3, 8], [1, 5]])
    sub_2d = model.decode(b_lean, patch_idx=idx_2d)
    expected = torch.stack([full["visual"][i, idx_2d[i]] for i in range(3)], dim=0)
    assert torch.allclose(sub_2d["visual"], expected, atol=1e-5)

    # Image encoding path and error paths fail loudly.
    img_obs = {"visual": torch.rand(2, 1, 3, 224, 224) * 2 - 1, "proprio": torch.randn(2, 1, 4)}
    with pytest.raises(ValueError, match="no encoder"):
        model.init_belief(img_obs)                                 # load_encoder=False rejects raw images
    with pytest.raises(ValueError, match="time axis of length 1"):
        model.init_belief({"visual": torch.randn(2, 2, 9, 8), "proprio": torch.randn(2, 2, 4)})
    with pytest.raises(ValueError, match="expected 9 patches"):
        model.encode_obs({"visual": torch.randn(2, 1, 16, 8), "proprio": torch.randn(2, 1, 4)})

    img_model = _tiny_kwm_patch(n_patches=196, encoder=DinoV2Encoder(backbone=FakeDino())).eval()
    assert img_model.init_belief(img_obs).K.shape == (2, 4, 16)


def test_kwm_patch_loss_does_not_depend_on_last_action():
    """The window's final action leads past the window and must not affect total_loss or any component."""
    model = _tiny_kwm_patch().eval()
    batch1 = _random_batch(model, batch=2, frames=5)
    batch2 = {
        "obs": batch1["obs"],
        "action": batch1["action"].clone(),
    }
    batch2["action"][:, -1] += 100.0                               # perturb only the unused last action

    torch.manual_seed(42)
    loss1, parts1 = model.loss(batch1)
    torch.manual_seed(42)
    loss2, parts2 = model.loss(batch2)
    assert torch.equal(loss1, loss2)
    for k in parts1:
        assert torch.equal(parts1[k], parts2[k]), k


def test_kwm_patch_loss_stop_grad_and_tau_floor():
    """L_rep does not push P backward through C's skip, Stage 2 leaves C untouched, and tau floors grads to zero."""
    model = _tiny_kwm_patch(tau=0.0).eval()
    batch = _random_batch(model, batch=2, frames=5)
    torch.manual_seed(0)
    _, parts = model.loss(batch)

    # d_dyn and d_rep have the exact same value; only their gradient routing differs.
    assert torch.allclose(parts["d_dyn"], parts["d_rep"], atol=1e-6)

    # L_rep must not send an opposing skip-connection gradient into P (previously cos ≈ -0.96).
    g_dyn = torch.autograd.grad(parts["L_dyn"], model.predictor.out_proj.weight, retain_graph=True)[0]
    g_rep_p = torch.autograd.grad(parts["L_rep"], model.predictor.out_proj.weight, retain_graph=True)[0]
    g_rep_c = torch.autograd.grad(parts["L_rep"], model.corrector.out_proj.weight, retain_graph=True)[0]
    assert g_dyn.norm() > 0 and g_rep_c.norm() > 0
    assert g_rep_p.norm() < 0.5 * g_dyn.norm()                     # skip anti-gradient is gone

    # Stage 2 open-loop losses flow into both P and C by default (detach_rollout_start=False),
    # while detach_rollout_start=True detaches both K_start and K_roll_target so C receives zero gradient.
    stage2 = parts["L_roll_match"] + parts["L_roll_rec_viz"] + parts["L_roll_prop"]
    g_stage2_c, g_stage2_p = torch.autograd.grad(
        stage2, [model.corrector.out_proj.weight, model.predictor.out_proj.weight], retain_graph=True
    )
    assert g_stage2_c.norm() > 0 and g_stage2_p.norm() > 0

    det_model = _tiny_kwm_patch(tau=0.0, detach_rollout_start=True).eval()
    _, det_parts = det_model.loss(batch)
    det_stage2 = det_parts["L_roll_match"] + det_parts["L_roll_rec_viz"] + det_parts["L_roll_prop"]
    g_det_c = torch.autograd.grad(det_stage2, det_model.corrector.out_proj.weight, retain_graph=True, allow_unused=True)[0]
    g_det_p = torch.autograd.grad(det_stage2, det_model.predictor.out_proj.weight)[0]
    assert g_det_c is None and g_det_p.norm() > 0

    # When every step distance is below tau, both L_dyn and L_rep clamp to tau with zero gradient.
    high_tau = _tiny_kwm_patch(tau=10.0).eval()
    _, hi_parts = high_tau.loss(batch)
    assert hi_parts["d_dyn"] < 10.0
    assert torch.allclose(hi_parts["L_dyn"], torch.tensor(10.0))
    assert torch.allclose(hi_parts["L_rep"], torch.tensor(10.0))
    g_hi_p = torch.autograd.grad(hi_parts["L_dyn"], high_tau.predictor.out_proj.weight, retain_graph=True)[0]
    g_hi_c = torch.autograd.grad(hi_parts["L_rep"], high_tau.corrector.out_proj.weight)[0]
    assert g_hi_p.abs().sum() == 0 and g_hi_c.abs().sum() == 0


def test_filter_rollout_preserves_gradients_for_grounding_losses():
    """FilterRollout keeps live graphs on K_closed, K_hat_closed and K_open so grounding losses train P and C."""
    model = _tiny_kwm_patch(l_prop=0.0, l_dyn=0.0, l_rep=0.0, l_var=0.0,
                            l_roll_match=0.0, l_roll_prop=0.0).eval()
    batch = _random_batch(model, batch=2, frames=5)

    # Visual grounding losses alone (all core weights zero) must still send non-zero gradients into both P and C.
    total, parts = model.loss(batch)
    g_p, g_c = torch.autograd.grad(total, [model.predictor.out_proj.weight, model.corrector.out_proj.weight])
    assert g_p.norm() > 0 and g_c.norm() > 0

    # Directly verify FilterRollout graphs that Lp-grounded subclasses (kwm_lp) will consume:
    # - K_hat_closed trains both P (directly) and C (via BPTT from K_0 .. K_{T-2}).
    # - K_open trains P and C by default (detach_rollout_start=False), and leaves C detached when True.
    _, _, rollout = model._run_filter_losses(batch)
    assert rollout.K_closed.requires_grad and rollout.K_hat_closed.requires_grad
    assert rollout.K_open is not None and rollout.K_open.requires_grad

    g_hat_p, g_hat_c = torch.autograd.grad(
        rollout.K_hat_closed.pow(2).mean(),
        [model.predictor.out_proj.weight, model.corrector.out_proj.weight],
        retain_graph=True,
    )
    assert g_hat_p.norm() > 0 and g_hat_c.norm() > 0

    g_open_p, g_open_c = torch.autograd.grad(
        rollout.K_open.pow(2).mean(),
        [model.predictor.out_proj.weight, model.corrector.out_proj.weight],
    )
    assert g_open_p.norm() > 0 and g_open_c.norm() > 0

    det_model = _tiny_kwm_patch(detach_rollout_start=True).eval()
    _, _, det_rollout = det_model._run_filter_losses(batch)
    g_det_p, g_det_c = torch.autograd.grad(
        det_rollout.K_open.pow(2).mean(),
        [det_model.predictor.out_proj.weight, det_model.corrector.out_proj.weight],
        allow_unused=True,
    )
    assert g_det_p is not None and g_det_p.norm() > 0 and g_det_c is None


def test_kwm_patch_loss_handles_batch_size_one_and_rollout_steps_zero():
    """B == 1 gives finite L_var == 0 (no NaN on size-1 val batches), rollout_steps == 0 skips Stage 2, short T raises."""
    model = _tiny_kwm_patch(window_len=5, rollout_steps=2).eval()
    loss_b1, parts_b1 = model.loss(_random_batch(model, batch=1, frames=5))
    assert torch.isfinite(loss_b1)
    assert parts_b1["L_var"].item() == 0.0                         # B < 2 returns 0 instead of NaN
    assert all(torch.isfinite(v) for v in parts_b1.values())

    # rollout_steps == 0 disables Stage 2 cleanly.
    no_roll = _tiny_kwm_patch(window_len=4, rollout_steps=0).eval()
    loss_nr, parts_nr = no_roll.loss(_random_batch(no_roll, batch=2, frames=4))
    assert torch.isfinite(loss_nr)
    assert parts_nr["L_roll_match"].item() == 0.0
    assert parts_nr["L_roll_rec_viz"].item() == 0.0
    assert parts_nr["L_roll_prop"].item() == 0.0

    # Short runtime batches fail loudly instead of producing NaN or stack errors.
    with pytest.raises(ValueError, match="at least 2 frames"):
        model.loss(_random_batch(model, batch=2, frames=1))
    with pytest.raises(ValueError, match="must be > loss.rollout_steps"):
        model.loss(_random_batch(model, batch=2, frames=2))


def test_predictor_and_corrector_train_noise_and_eval_determinism():
    """Predictor and Corrector derive sigma from norms.K_noise_sigma, inject noise only in train() mode, and reject negative noise_scale."""
    torch.manual_seed(0)
    d_K = 16
    pred = Predictor(d_K=d_K, n_A=2, d_a=10, depth=1, n_heads=4, norm="sphericalnorm", noise_scale=0.1)
    corr = Corrector(
        d_obs=16, n_glob=2, d_K=d_K, n_heads_perception=4,
        n_patches=9, d_pos=8, d_viz=12, n_proprio=2, d_proprio=4,
        depth=1, n_heads_corrector=4, norm="sphericalnorm", noise_scale=0.2,
    )
    assert pred.sigma == pytest.approx(0.1 / math.sqrt(d_K))       # scales by 1/sqrt(d_K) under sphericalnorm
    assert corr.sigma == pytest.approx(0.2 / math.sqrt(d_K))

    # Changing noise_scale dynamically updates the sigma property.
    pred.noise_scale = 0.0
    assert pred.sigma == 0.0
    pred.noise_scale = 0.1

    K = make_K_norm("sphericalnorm", d_K)(torch.randn(2, 6, d_K))
    a = torch.randn(2, 10)
    obs = _random_obs()

    # In train() mode with noise_scale > 0, outputs vary across draws while staying on the unit sphere.
    pred.train()
    corr.train()
    p1, p2 = pred(K, a), pred(K, a)
    c1, d1, _ = corr(K, obs)
    c2, d2, _ = corr(K, obs)
    assert not torch.allclose(p1, p2)
    assert not torch.allclose(c1, c2)
    assert torch.equal(d1, torch.zeros_like(K)) and torch.equal(d2, torch.zeros_like(K))  # delta_K stays noiseless
    assert torch.allclose(p1.norm(dim=-1), torch.ones(2, 6), atol=1e-5)                   # stays on K's manifold
    assert torch.allclose(c1.norm(dim=-1), torch.ones(2, 6), atol=1e-5)

    # In eval() mode, noise is disabled and both modules return exact identity on zero-init out_proj.
    pred.eval()
    corr.eval()
    assert torch.allclose(pred(K, a), K, atol=1e-5)
    assert torch.allclose(corr(K, obs)[0], K, atol=1e-5)

    # Negative noise_scale fails loudly in both configs and modules.
    with pytest.raises(ValueError, match="noise_scale"):
        PredictorConfig(noise_scale=-0.05)
    with pytest.raises(ValueError, match="noise_scale"):
        CorrectorConfig(noise_scale=-0.05)
    with pytest.raises(ValueError, match="noise_scale"):
        Predictor(d_K=d_K, n_A=2, d_a=10, depth=1, n_heads=4, norm="rmsnorm", noise_scale=-0.1)


def test_kwm_patch_train_mode_noise_preserves_mean_distance_and_eval_determinism():
    """KWMPatch wires separate predictor/corrector noise_scales, keeps d_dyn == d_rep under train noise, and stays deterministic in eval."""
    model = KWMPatch.from_config({
        "load_encoder": False, "n_K": 4, "d_K": 16, "K_norm": "sphericalnorm",
        "init_belief_steps": 2, "n_patches": 9, "visual_dim": 8, "proprio_dim": 4,
        "perception": {"d_obs": 16, "n_glob": 2, "n_heads": 2, "d_pos": 8, "n_proprio": 2},
        "predictor": {"n_A": 2, "depth": 1, "n_heads": 2, "noise_scale": 0.1},
        "corrector": {"depth": 1, "n_heads": 2, "noise_scale": 0.2},
        "proprio_readout": {"d_prop": 16, "depth": 1, "n_heads": 2},
        "decoder": {"d_dec": 16, "depth": 1, "n_heads": 2, "d_pos": 8},
        "loss": {"window_len": 5, "rollout_steps": 2, "n_rec_patches": 4, "tau": 0.0, "detach_rollout_start": True},
    })
    assert model.predictor.sigma == pytest.approx(0.1 / math.sqrt(16))
    assert model.corrector.sigma == pytest.approx(0.2 / math.sqrt(16))
    torch.nn.init.normal_(model.predictor.out_proj.weight, std=0.1)
    torch.nn.init.normal_(model.corrector.out_proj.weight, std=0.1)

    batch = _random_batch(model, batch=2, frames=5)

    # In train() mode: d_dyn and d_rep still match exactly (both compare against C's noiseless mean K_rep),
    # Stage 2 still leaves C untouched, and noisy forward states differ from clean eval forward states.
    model.train()
    torch.manual_seed(0)
    loss_train_1, parts_train = model.loss(batch)
    assert torch.allclose(parts_train["d_dyn"], parts_train["d_rep"], atol=1e-6)
    stage2 = parts_train["L_roll_match"] + parts_train["L_roll_rec_viz"] + parts_train["L_roll_prop"]
    g_stage2_c = torch.autograd.grad(stage2, model.corrector.out_proj.weight, allow_unused=True)[0]
    assert g_stage2_c is None

    # Noise active in train() mode changes the loss relative to noiseless eval() mode (same patch & K_0 seed).
    model.eval()
    torch.manual_seed(0)
    loss_eval_1, _ = model.loss(batch)
    torch.manual_seed(0)
    loss_eval_2, _ = model.loss(batch)
    assert torch.equal(loss_eval_1, loss_eval_2)                   # eval() is strictly deterministic
    assert not torch.allclose(loss_train_1, loss_eval_1)           # train() noise actually perturbed the pass


def test_kwm_patch_optimizer_splits_decay_and_validates_optimization_settings():
    """AdamW decays linear weights only (never biases, norms, or learned queries/embeddings) and config validates optimization fields."""
    model = _tiny_kwm_patch(n_patches=196, encoder=DinoV2Encoder(backbone=FakeDino()))
    opts = model.configure_optimizers()
    assert len(opts) == 1
    groups = {g["weight_decay"]: g["params"] for g in opts[0].param_groups}
    assert set(groups) == {model.cfg.weight_decay, 0.0}

    decay_ids = {id(p) for p in groups[model.cfg.weight_decay]}
    no_decay_ids = {id(p) for p in groups[0.0]}
    assert decay_ids.isdisjoint(no_decay_ids)                      # every trainable parameter appears once

    # Every frozen encoder parameter is excluded; linear weights decay; biases, norms, and learned tokens do not.
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert id(p) not in decay_ids and id(p) not in no_decay_ids, name
        elif name.endswith(".bias") or "norm" in name or name.endswith(("_emb", ".query", ".x_q_glob")):
            assert id(p) in no_decay_ids, f"should not decay {name}"
        else:
            assert id(p) in decay_ids, f"should decay {name}"

    assert model.optimization_settings() == {
        "grad_clip": model.cfg.grad_clip,
        "warmup_steps": model.cfg.warmup_steps,
        "lr_schedule": model.cfg.lr_schedule,
    }

    # Invalid optimization and dropout settings fail loudly at construction.
    for bad in (
        {"lr": 0.0},
        {"weight_decay": -1e-3},
        {"grad_clip": 0.0},
        {"warmup_steps": -1},
        {"lr_schedule": "linear"},
    ):
        with pytest.raises(ValueError):
            KWMPatchConfig(**bad)
    for cls in (PredictorConfig, CorrectorConfig, ProprioReadoutConfig, DecoderConfig):
        with pytest.raises(ValueError, match="dropout"):
            cls(dropout=1.0)
        with pytest.raises(ValueError, match="dropout"):
            cls(dropout=-0.1)


def test_noise_after_norm_blocks_radial_inflation_and_qk_norm_bounds_attention():
    """Normalizing K + delta_K before noise prevents radial delta_K inflation from shrinking sigma, and QK-Norm bounds attention scale."""
    d_K = 16
    pred = Predictor(d_K=d_K, n_A=2, d_a=10, depth=1, n_heads=4, norm="rmsnorm", noise_scale=0.1)
    corr = Corrector(
        d_obs=16, n_glob=2, d_K=d_K, n_heads_perception=4, n_patches=9, d_pos=8, d_viz=12,
        n_proprio=2, d_proprio=4, depth=1, n_heads_corrector=4, norm="rmsnorm", noise_scale=0.1,
    )
    pred.train()
    corr.train()

    # Use a constant-direction K = [1, 1, ..., 1] (already on rmsnorm's manifold) so setting out_proj.bias = 10 * K
    # injects a pure radial inflation delta_K = 10 * K. Effective noise perturbation must stay identical.
    K = torch.ones(2, 4, d_K)
    a = torch.randn(2, 10)
    obs = _random_obs()

    for mod, call in ((pred, lambda m: m(K, a, generator=torch.Generator().manual_seed(7))),
                      (corr, lambda m: m(K, obs, generator=torch.Generator().manual_seed(7))[0])):
        with torch.no_grad():
            mod.out_proj.weight.zero_()
            mod.out_proj.bias.zero_()
            out_zero = call(mod)                                     # delta_K = 0 -> K_mean = K, then + sigma * eps
            mod.out_proj.bias.fill_(10.0)                            # delta_K = 10 * K -> K_mean = norm(11 * K) == K
            out_inflated = call(mod)                                 # identical noise draw on identical K_mean
        assert torch.allclose(out_zero, out_inflated, atol=1e-5)     # radial inflation cannot shrink sigma

    # QK-Norm: scaling Q/K projections by 100x leaves attention weights invariant when qk_norm=True (unlike False).
    from kwm.models.kwm_core.blocks import MultiHeadAttention

    x_q = torch.randn(2, 4, 16)
    x_kv = torch.randn(2, 6, 16)
    attn_on = MultiHeadAttention(d_x_q=16, d_x_kv=16, dim=16, n_heads=4, qk_norm=True)
    attn_off = MultiHeadAttention(d_x_q=16, d_x_kv=16, dim=16, n_heads=4, qk_norm=False)
    assert attn_on.q_norm is not None and attn_on.k_norm is not None
    assert attn_off.q_norm is None and attn_off.k_norm is None

    _, w_before = attn_on(x_q, x_kv, return_attn=True)
    with torch.no_grad():
        attn_on.to_q.weight.mul_(100.0)
        attn_on.to_kv.weight.mul_(100.0)
    _, w_after = attn_on(x_q, x_kv, return_attn=True)
    assert torch.allclose(w_before, w_after, atol=1e-5)              # QK-Norm absorbs 100x Q/K weight growth

    # KWMPatch wires qk_norm into every attention module (and disables all of them when qk_norm=False).
    base_cfg = {
        "load_encoder": False, "n_K": 4, "d_K": 16, "n_patches": 9, "visual_dim": 8, "proprio_dim": 4,
        "perception": {"d_obs": 16, "n_glob": 2, "n_heads": 2, "d_pos": 8, "n_proprio": 2},
        "predictor": {"n_A": 2, "depth": 1, "n_heads": 2},
        "corrector": {"depth": 1, "n_heads": 2},
        "proprio_readout": {"d_prop": 16, "depth": 1, "n_heads": 2},
        "decoder": {"d_dec": 16, "depth": 1, "n_heads": 2, "d_pos": 8},
        "loss": {"window_len": 5, "rollout_steps": 2, "n_rec_patches": 4},
    }
    m_on = KWMPatch.from_config({**base_cfg, "qk_norm": True})
    m_off = KWMPatch.from_config({**base_cfg, "qk_norm": False})
    on_attns = [mod for mod in m_on.modules() if isinstance(mod, MultiHeadAttention)]
    off_attns = [mod for mod in m_off.modules() if isinstance(mod, MultiHeadAttention)]
    assert len(on_attns) >= 5 and all(a.q_norm is not None and a.k_norm is not None for a in on_attns)
    assert len(off_attns) == len(on_attns) and all(a.q_norm is None and a.k_norm is None for a in off_attns)


def test_kwm_core_owns_filter_and_shared_proprio_readout(monkeypatch):
    """kwm_core owns P, C (with R), and shared ProprioReadout D_prop (L_prop/L_roll_prop), with no visual Decoder."""
    from dataclasses import dataclass, field, fields
    from types import SimpleNamespace

    import kwm.models.kwm_core as kwm_core

    # Core configs and package exports include shared ProprioReadout and proprio loss weights, never visual Decoder.
    assert "proprio_readout" in {f.name for f in fields(KWMCoreConfig)}
    assert {"l_prop", "l_roll_prop"}.issubset({f.name for f in fields(CoreLossConfig)})
    assert hasattr(kwm_core, "ProprioReadout") and hasattr(kwm_core, "ProprioReadoutConfig")
    assert not hasattr(kwm_core, "Decoder")

    @dataclass
    class _PureCoreConfig(KWMCoreConfig):
        name: str = "pure_core"
        loss: CoreLossConfig = field(default_factory=CoreLossConfig)

    class _PureCoreModel(KWMBase):
        CONFIG_CLS = _PureCoreConfig

    cfg = _PureCoreConfig(
        load_encoder=False, n_K=4, d_K=16, init_belief_steps=1, n_patches=9, visual_dim=8, proprio_dim=4,
        perception=PerceptionConfig(d_obs=16, n_glob=2, n_heads=2, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=1, n_heads=2),
        corrector=CorrectorConfig(depth=1, n_heads=2),
        proprio_readout=kwm_core.ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2),
        loss=CoreLossConfig(window_len=4, rollout_steps=2),
    )
    model = _PureCoreModel(cfg).eval()
    assert not hasattr(model, "decoder")
    assert hasattr(model, "proprio_readout") and hasattr(model, "read_proprio")
    seen_prefixes = list(dict.fromkeys(k.split(".", 1)[0] for k in model.trainable_state_dict()))
    assert seen_prefixes == ["predictor", "corrector", "proprio_readout"]

    batch = {
        "obs": {"visual": torch.randn(2, 4, 9, 8), "proprio": torch.randn(2, 4, 4)},
        "action": torch.randn(2, 4, cfg.model_action_dim),
    }
    core_loss, core_parts, rollout = model._run_filter_losses(batch)
    assert torch.isfinite(core_loss)
    assert set(core_parts) == {
        "L_prop", "L_dyn", "L_rep", "L_var", "L_roll_match", "L_roll_prop", "d_dyn", "d_rep", "delta_K_norm",
    }
    assert set(rollout.obs) == {"visual", "proprio"}
    assert rollout.obs_open is not None and set(rollout.obs_open) == {"visual", "proprio"}
    assert model.read_proprio(rollout.K_closed).shape == (2, 4, 4)

    # KWMBase.configure_perf compiles predictor, corrector, and proprio_readout transformers.
    compiled = []
    for label, mod in (
        ("predictor", model.predictor.transformer),
        ("corrector", model.corrector.transformer),
        ("proprio_readout", model.proprio_readout.transformer),
    ):
        monkeypatch.setattr(mod, "compile", lambda mode=None, _l=label: compiled.append((_l, mode)))
    model.configure_perf(SimpleNamespace(compile=True, compile_mode="default", fused_optimizer=True))
    assert model._fused_optimizer is True
    assert compiled == [("predictor", "default"), ("corrector", "default"), ("proprio_readout", "default")]


def test_kwm_patch_configure_perf_and_checkpoint_optimizer_compatibility(tmp_path, monkeypatch):
    """KWMPatch compiles all four stacks, keeps its submodule order, and round-trips a checkpoint with optimizer state."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from kwm.runs import load_checkpoint, load_run, save_checkpoint, save_config

    model = _tiny_kwm_patch()

    # configure_perf compiles predictor, corrector, proprio_readout, and decoder transformers.
    compiled = []
    for label, mod in (
        ("predictor", model.predictor.transformer),
        ("corrector", model.corrector.transformer),
        ("proprio_readout", model.proprio_readout.transformer),
        ("decoder", model.decoder.transformer),
    ):
        monkeypatch.setattr(mod, "compile", lambda mode=None, _l=label: compiled.append((_l, mode)))
    model.configure_perf(SimpleNamespace(compile=False, compile_mode="default", fused_optimizer=False))
    assert compiled == [] and model._fused_optimizer is False
    model.configure_perf(SimpleNamespace(compile=True, compile_mode="reduce-overhead", fused_optimizer=True))
    assert model._fused_optimizer is True
    assert compiled == [
        ("predictor", "reduce-overhead"),
        ("corrector", "reduce-overhead"),
        ("proprio_readout", "reduce-overhead"),
        ("decoder", "reduce-overhead"),
    ]

    # Top-level module registration order stays predictor -> corrector -> proprio_readout -> decoder,
    # because AdamW state is saved by parameter position: reordering submodules would break resuming older runs.
    seen_prefixes = list(dict.fromkeys(k.split(".", 1)[0] for k in model.trainable_state_dict()))
    assert seen_prefixes == ["predictor", "corrector", "proprio_readout", "decoder"]

    # Round-trip save_config + save_checkpoint (with AdamW state) -> load_run + load_checkpoint resume.
    opts = model.configure_optimizers()
    batch = _random_batch(model, batch=2, frames=5)
    loss, parts = model.loss(batch)
    w = model.cfg.loss
    expected_total = (
        w.l_rec_viz * parts["L_rec_viz"] + w.l_pred_viz * parts["L_pred_viz"] +
        w.l_init_rec_viz * parts["L_init_rec_viz"] + w.l_prop * parts["L_prop"] +
        w.l_dyn * parts["L_dyn"] + w.l_rep * parts["L_rep"] + w.l_var * parts["L_var"] +
        w.l_roll_match * parts["L_roll_match"] + w.l_roll_rec_viz * parts["L_roll_rec_viz"] +
        w.l_roll_prop * parts["L_roll_prop"]
    )
    assert torch.allclose(loss, expected_total, atol=1e-6)
    loss.backward()
    opts[0].step()

    run_dir = tmp_path / "run"
    save_config(run_dir, OmegaConf.create({"model": OmegaConf.structured(model.cfg)}))
    save_checkpoint(run_dir, model, opts, epoch=1, step=1)

    _, reloaded = load_run(run_dir, checkpoint="last.pt", map_location="cpu")
    for k, v in model.trainable_state_dict().items():
        assert torch.equal(reloaded.trainable_state_dict()[k], v), k

    resumed_opts = reloaded.configure_optimizers()
    ckpt_state = load_checkpoint(run_dir / "checkpoints" / "last.pt", reloaded, resumed_opts, map_location="cpu")
    assert (ckpt_state.epoch, ckpt_state.step) == (1, 1)
    assert len(resumed_opts[0].state) == sum(len(g["params"]) for g in resumed_opts[0].param_groups)


def test_kwm_patch_visual_loss_options_rollout_detach_and_old_checkpoint_compat(tmp_path):
    """Default uses predictive L_pred_viz + t=0 L_init_rec_viz + live Stage 2 + l_rep=0.02; options toggle cleanly; older runs load."""
    from omegaconf import OmegaConf

    from kwm.runs import load_checkpoint, load_run, save_checkpoint, save_config

    defaults = PatchLossConfig()
    assert defaults.l_pred_viz == 1.0 and defaults.l_init_rec_viz == 0.1 and defaults.l_rec_viz == 0.0
    assert defaults.detach_rollout_start is False and defaults.l_rep == 0.02

    # 1. Default mode: L_pred_viz > 0, L_init_rec_viz > 0, L_rec_viz == 0.0, Stage 2 live into C.
    default_model = _tiny_kwm_patch(window_len=4, rollout_steps=2).eval()
    _, parts_def = default_model.loss(_random_batch(default_model, batch=2, frames=4))
    assert parts_def["L_pred_viz"].item() > 0.0 and parts_def["L_init_rec_viz"].item() > 0.0
    assert parts_def["L_rec_viz"].item() == 0.0

    # 2. Predictive-only mode (l_rec_viz=0, l_pred_viz=1, l_init_rec_viz=0): trains P, C, D_vis with zero gradient through C on frame T - 1.
    pred_only = _tiny_kwm_patch(
        window_len=2, rollout_steps=0,
        l_rec_viz=0.0, l_pred_viz=1.0, l_init_rec_viz=0.0,
        l_prop=0.0, l_dyn=0.0, l_rep=0.0, l_var=0.0,
        l_roll_match=0.0, l_roll_rec_viz=0.0, l_roll_prop=0.0,
    ).eval()
    batch = _random_batch(pred_only, batch=2, frames=2)
    batch["obs"]["proprio"] = batch["obs"]["proprio"].clone().requires_grad_(True)
    total_pred, parts_pred = pred_only.loss(batch)
    assert parts_pred["L_rec_viz"].item() == 0.0 and parts_pred["L_init_rec_viz"].item() == 0.0
    assert parts_pred["L_pred_viz"].item() > 0.0 and torch.allclose(total_pred, parts_pred["L_pred_viz"], atol=1e-6)

    g_p, g_c, g_d, g_prop = torch.autograd.grad(
        total_pred,
        [pred_only.predictor.out_proj.weight, pred_only.corrector.out_proj.weight,
         pred_only.decoder.visual_head.weight, batch["obs"]["proprio"]],
    )
    assert g_p.norm() > 0 and g_c.norm() > 0 and g_d.norm() > 0
    assert g_prop[:, 0].norm() > 0                                    # O_0 enters K_0 via init_belief (C) -> P -> K_hat_1
    assert g_prop[:, 1].abs().max().item() == 0.0                     # O_1 only enters C at t=1, which L_pred_viz never decodes

    # 3. t=0-only anchor (l_init_rec_viz > 0): trains C (on O_0) and D_vis, leaving P and O_1 untouched.
    init_only = _tiny_kwm_patch(
        window_len=2, rollout_steps=0,
        l_rec_viz=0.0, l_pred_viz=0.0, l_init_rec_viz=0.5,
        l_prop=0.0, l_dyn=0.0, l_rep=0.0, l_var=0.0,
        l_roll_match=0.0, l_roll_rec_viz=0.0, l_roll_prop=0.0,
    ).eval()
    batch_init = _random_batch(init_only, batch=2, frames=2)
    batch_init["obs"]["proprio"] = batch_init["obs"]["proprio"].clone().requires_grad_(True)
    total_init, parts_init = init_only.loss(batch_init)
    assert parts_init["L_rec_viz"].item() == 0.0 and parts_init["L_pred_viz"].item() == 0.0
    assert parts_init["L_init_rec_viz"].item() > 0.0
    assert torch.allclose(total_init, 0.5 * parts_init["L_init_rec_viz"], atol=1e-6)

    g_ip, g_ic, g_id, g_iprop = torch.autograd.grad(
        parts_init["L_init_rec_viz"],
        [init_only.predictor.out_proj.weight, init_only.corrector.out_proj.weight,
         init_only.decoder.visual_head.weight, batch_init["obs"]["proprio"]],
        allow_unused=True,
    )
    assert g_ip is None or g_ip.abs().max().item() == 0.0             # K_0 comes from init_belief only, never P
    assert g_ic is not None and g_ic.norm() > 0 and g_id is not None and g_id.norm() > 0
    assert g_iprop[:, 0].norm() > 0 and g_iprop[:, 1].abs().max().item() == 0.0  # t=0 anchored; t>=1 gets zero gradient

    # 4. Optional posterior reconstruction (l_rec_viz > 0) decodes K_closed (including K_1), so O_1 gets gradient via C.
    with_post = _tiny_kwm_patch(
        window_len=2, rollout_steps=0,
        l_rec_viz=1.0, l_pred_viz=0.0, l_init_rec_viz=0.0,
        l_prop=0.0, l_dyn=0.0, l_rep=0.0, l_var=0.0,
        l_roll_match=0.0, l_roll_rec_viz=0.0, l_roll_prop=0.0,
    ).eval()
    batch_post = _random_batch(with_post, batch=2, frames=2)
    batch_post["obs"]["proprio"] = batch_post["obs"]["proprio"].clone().requires_grad_(True)
    _, parts_post = with_post.loss(batch_post)
    assert parts_post["L_rec_viz"].item() > 0.0 and parts_post["L_pred_viz"].item() == 0.0
    g_prop_post = torch.autograd.grad(parts_post["L_rec_viz"], batch_post["obs"]["proprio"])[0]
    assert g_prop_post[:, 1].norm() > 0                               # posterior L_rec_viz reaches C on frame 1

    # 5. Stage 2 default detach_rollout_start=False flows open-loop rollout gradients back into C and K_0.
    live_roll = _tiny_kwm_patch(
        window_len=4, rollout_steps=2,
        l_rec_viz=0.0, l_pred_viz=0.0, l_init_rec_viz=0.0,
        l_prop=0.0, l_dyn=0.0, l_rep=0.0, l_var=0.0,
    ).eval()
    batch_roll = _random_batch(live_roll, batch=2, frames=4)
    batch_roll["obs"]["proprio"] = batch_roll["obs"]["proprio"].clone().requires_grad_(True)
    total_roll, parts_roll = live_roll.loss(batch_roll)
    assert parts_roll["L_roll_rec_viz"].item() > 0.0
    g_rp, g_rc, g_rprop = torch.autograd.grad(
        total_roll,
        [live_roll.predictor.out_proj.weight, live_roll.corrector.out_proj.weight, batch_roll["obs"]["proprio"]],
    )
    assert g_rp.norm() > 0 and g_rc.norm() > 0 and g_rprop[:, 0].norm() > 0  # K_0 and C receive Stage-2 rollout gradients

    # 6. Backward compatibility: saved runs from before PR #85, from PR #85, and from PR #86 all reload weights & AdamW state cleanly.
    base = _tiny_kwm_patch(window_len=4, rollout_steps=2)
    opts = base.configure_optimizers()
    loss_b, _ = base.loss(_random_batch(base, batch=2, frames=4))
    loss_b.backward()
    opts[0].step()

    for label, drop_keys, loss_override, expect in (
        ("pre_pr85", ("l_pred_viz", "l_init_rec_viz", "detach_rollout_start"), {"l_rec_viz": 1.0, "l_rep": 0.1}, (1.0, 1.0, 0.1, False, 0.1)),
        ("pr85", ("l_init_rec_viz", "detach_rollout_start"), {"l_rec_viz": 0.0, "l_pred_viz": 1.0, "l_rep": 0.1}, (0.0, 1.0, 0.1, False, 0.1)),
        ("pr86", (), {"l_rec_viz": 1.0, "l_pred_viz": 0.0, "l_init_rec_viz": 0.0, "detach_rollout_start": True, "l_rep": 0.1}, (1.0, 0.0, 0.0, True, 0.1)),
    ):
        old_dir = tmp_path / label
        model_dict = OmegaConf.to_container(OmegaConf.structured(base.cfg), resolve=True)
        for k in drop_keys:
            model_dict["loss"].pop(k, None)
        model_dict["loss"].update(loss_override)
        save_config(old_dir, OmegaConf.create({"model": model_dict}))
        save_checkpoint(old_dir, base, opts, epoch=1, step=1)

        _, reloaded = load_run(old_dir, checkpoint="last.pt", map_location="cpu")
        assert (
            reloaded.cfg.loss.l_rec_viz, reloaded.cfg.loss.l_pred_viz,
            reloaded.cfg.loss.l_init_rec_viz, reloaded.cfg.loss.detach_rollout_start,
            reloaded.cfg.loss.l_rep,
        ) == expect
        resumed = reloaded.configure_optimizers()
        load_checkpoint(old_dir / "checkpoints" / "last.pt", reloaded, resumed, map_location="cpu")
        assert len(resumed[0].state) == sum(len(g["params"]) for g in resumed[0].param_groups)

