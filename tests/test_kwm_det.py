"""Tests for deterministic K-WM's norms, embeddings, perception readout, predictor, corrector and decoder (kwm/models/kwm_det).

Everything runs offline on CPU with tiny dimensions so no DINOv2 weights are
downloaded.
"""

from __future__ import annotations

import math

import pytest
import torch
from omegaconf.errors import ConfigKeyError, ValidationError

from kwm.models.kwm_det import (
    Corrector,
    CorrectorConfig,
    Decoder,
    DecoderConfig,
    K_NORMS,
    KWMDet,
    KWMDetConfig,
    PerceptionConfig,
    PerceptionReadout,
    Predictor,
    PredictorConfig,
    make_K_norm,
)
from kwm.models.kwm_det.embeddings import Vec2TokensEmbedding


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
    cfg = KWMDetConfig(
        load_encoder=False, n_K=8, d_K=32,
        perception=PerceptionConfig(d_obs=32, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=2, n_heads=4),
        corrector=CorrectorConfig(depth=2, n_heads=4),
    )
    model = KWMDet(cfg)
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


def test_kwm_det_wires_corrector_from_config():
    """KWMDet builds Corrector from KWMDetConfig and keeps corrector weights in trainable_state_dict."""
    cfg = KWMDetConfig(
        load_encoder=False, n_K=8, d_K=32, n_patches=16, visual_dim=24, proprio_dim=4,
        perception=PerceptionConfig(d_obs=32, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=2, n_heads=4),
        corrector=CorrectorConfig(depth=2, n_heads=4),
    )
    model = KWMDet(cfg)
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


# ------------------------------------------------------------------ decoder


def _tiny_decoder(d_dec: int = 16, d_K: int = 16, depth: int = 2, n_heads: int = 4,
                  n_patches: int = 9, d_pos: int = 8, d_viz: int = 12, d_proprio: int = 4) -> Decoder:
    """Build a small CPU-friendly Decoder (3 x 3 visual grid)."""
    return Decoder(
        d_dec=d_dec, depth=depth, n_heads=n_heads, d_K=d_K,
        n_patches=n_patches, d_pos=d_pos, d_viz=d_viz, d_proprio=d_proprio,
    )


def test_decoder_output_shapes_and_patch_subsampling_match_full_decode():
    """Full and subsampled decodes (1D and 2D patch_idx) match exactly for B > 1 and d_dec != d_K."""
    torch.manual_seed(0)
    dec = _tiny_decoder(d_dec=20, d_K=16, n_heads=4).eval()        # d_dec != d_K exercises cross-width attention
    K = torch.randn(3, 6, 16)                                      # B = 3 > 1 ensures query batch expansion works

    full = dec(K)
    assert full["visual"].shape == (3, 9, 12)                      # (B, n_patches, d_viz)
    assert full["proprio"].shape == (3, 4)                         # 2D (B, d_proprio), matching single-frame obs["proprio"]

    # 1D patch_idx: shared subset across the batch (e.g. planning cost).
    idx_1d = torch.tensor([0, 4, 8])
    sub_1d = dec(K, patch_idx=idx_1d)
    assert sub_1d["visual"].shape == (3, 3, 12)
    assert sub_1d["proprio"].shape == (3, 4)
    assert torch.allclose(sub_1d["visual"], full["visual"][:, idx_1d], atol=1e-5)
    assert torch.allclose(sub_1d["proprio"], full["proprio"], atol=1e-5)

    # 2D patch_idx: per-example subset across the batch (e.g. change-weighted L_rec).
    idx_2d = torch.tensor([[0, 2, 5], [8, 1, 3], [4, 4, 7]])
    sub_2d = dec(K, patch_idx=idx_2d)
    assert sub_2d["visual"].shape == (3, 3, 12)
    expected_2d = torch.stack([full["visual"][b, idx_2d[b]] for b in range(3)], dim=0)
    assert torch.allclose(sub_2d["visual"], expected_2d, atol=1e-5)
    assert torch.allclose(sub_2d["proprio"], full["proprio"], atol=1e-5)


def test_decoder_is_permutation_invariant_over_k():
    """Permuting K's tokens leaves both decoded modalities unchanged, while changing K changes both."""
    torch.manual_seed(0)
    dec = _tiny_decoder().eval()
    K = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    perm = torch.tensor([4, 0, 5, 2, 1, 3])                        # arbitrary permutation of the 6 tokens

    out = dec(K)
    out_perm = dec(K[:, perm])
    assert torch.allclose(out_perm["visual"], out["visual"], atol=1e-5)
    assert torch.allclose(out_perm["proprio"], out["proprio"], atol=1e-5)

    # A genuinely different K (not a constant scalar shift, which pre-LayerNorm cancels) changes both heads.
    K_other = make_K_norm(name="rmsnorm", d_K=16)(torch.randn(2, 6, 16))
    out_other = dec(K_other)
    assert not torch.allclose(out_other["visual"], out["visual"])
    assert not torch.allclose(out_other["proprio"], out["proprio"])


def test_decoder_gradients_reach_k_and_all_parameters():
    """Reconstruction loss backpropagates into K, query embeddings, transformer and both output heads."""
    torch.manual_seed(0)
    dec = _tiny_decoder()
    K = torch.randn(2, 6, 16, requires_grad=True)

    out = dec(K)
    loss = out["visual"].pow(2).mean() + out["proprio"].pow(2).mean()
    loss.backward()

    assert K.grad is not None and K.grad.abs().sum() > 0
    assert dec.visual_emb.pos_proj.weight.grad.abs().sum() > 0
    assert dec.visual_emb.mod_emb.grad.abs().sum() > 0
    assert dec.proprio_emb.grad.abs().sum() > 0
    assert dec.transformer.blocks[0].attention.to_q.weight.grad.abs().sum() > 0
    assert dec.transformer.blocks[0].attention.to_kv.weight.grad.abs().sum() > 0
    assert dec.visual_head.weight.grad.abs().sum() > 0
    assert dec.proprio_head.weight.grad.abs().sum() > 0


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


def test_kwm_det_wires_decoder_from_config():
    """KWMDet builds Decoder from KWMDetConfig and keeps decoder weights in trainable_state_dict."""
    cfg = KWMDetConfig(
        load_encoder=False, n_K=8, d_K=32, n_patches=16, visual_dim=24, proprio_dim=4,
        perception=PerceptionConfig(d_obs=32, n_glob=2, n_heads=4, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=2, n_heads=4),
        corrector=CorrectorConfig(depth=2, n_heads=4),
        decoder=DecoderConfig(d_dec=24, depth=2, n_heads=4, d_pos=8),
    )
    model = KWMDet(cfg)
    K = torch.randn(2, cfg.n_K, cfg.d_K)
    out = model.decoder(K)
    assert out["visual"].shape == (2, cfg.n_patches, cfg.visual_dim)
    assert out["proprio"].shape == (2, cfg.proprio_dim)
    assert any(k.startswith("decoder.") for k in model.trainable_state_dict())


# ------------------------------------------------------------------- config


def test_kwm_det_from_config_merges_nested_subconfigs_and_validates():
    """from_config reconstructs nested dataclasses from partial dicts and rejects unknown keys or bad types."""
    model = KWMDet.from_config({
        "load_encoder": False,
        "n_K": 6,
        "d_K": 32,
        "perception": {"d_obs": 32, "n_glob": 3, "n_heads": 4, "d_pos": 8},
        "predictor": {"depth": 2, "n_heads": 4},
        "corrector": {"depth": 3, "n_heads": 4},
        "decoder": {"d_dec": 32, "depth": 1, "n_heads": 4, "d_pos": 8},
    })
    assert isinstance(model.cfg.perception, PerceptionConfig)
    assert isinstance(model.cfg.predictor, PredictorConfig)
    assert isinstance(model.cfg.corrector, CorrectorConfig)
    assert isinstance(model.cfg.decoder, DecoderConfig)
    # Overridden nested fields take effect while omitted ones keep their dataclass defaults.
    assert len(model.predictor.transformer.blocks) == 2
    assert len(model.corrector.transformer.blocks) == 3
    assert len(model.decoder.transformer.blocks) == 1
    assert model.cfg.perception.n_proprio == PerceptionConfig().n_proprio
    assert model.cfg.predictor.n_A == PredictorConfig().n_A
    assert model.cfg.corrector.hidden_ratio == CorrectorConfig().hidden_ratio
    assert model.cfg.decoder.hidden_ratio == DecoderConfig().hidden_ratio

    # Separate default configs must not share mutable sub-config instances.
    cfg_a, cfg_b = KWMDetConfig(), KWMDetConfig()
    assert cfg_a.predictor is not cfg_b.predictor
    assert cfg_a.corrector is not cfg_b.corrector
    assert cfg_a.perception is not cfg_b.perception
    assert cfg_a.decoder is not cfg_b.decoder

    # Unknown nested keys, old flat suffixed keys, and wrong types all fail loudly.
    with pytest.raises(ConfigKeyError):
        KWMDet.from_config({"load_encoder": False, "predictor": {"dpeth": 2}})
    with pytest.raises(ConfigKeyError):
        KWMDet.from_config({"load_encoder": False, "decoder": {"dpeth": 2}})
    with pytest.raises(ConfigKeyError):
        KWMDet.from_config({"load_encoder": False, "depth_predictor": 2})
    with pytest.raises(ValidationError):
        KWMDet.from_config({"load_encoder": False, "corrector": {"depth": "lots"}})
    with pytest.raises(ValidationError):
        KWMDet.from_config({"load_encoder": False, "decoder": {"depth": "lots"}})
