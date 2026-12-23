"""Unit tests for the shared belief planner (kwm/planning) and model planning hooks (KWMPatch, DinoWM).

All tests run offline on CPU with tiny model dimensions and zero downloads.
Run with ``uv run pytest tests/test_belief_planning.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kwm.models.dino_wm import CEMConfig, DinoWM, DinoWMConfig, objective_last, plan_cem as plan_dino_cem
from kwm.models.kwm_core import (
    CorrectorConfig,
    PerceptionConfig,
    PredictorConfig,
)
from kwm.models.kwm_patch import (
    DecoderConfig,
    KWMPatch,
    KWMPatchConfig,
    PatchLossConfig,
    ProprioReadoutConfig,
)
from kwm.planning import BeliefCEMConfig, plan_belief_cem, plan_belief_mpc
from kwm.suites.common import PlanReporter


def _tiny_kwm_patch(seed: int = 0, *, n_plan_patches: int | None = None,
                    viz_target_layernorm: bool = True, wake_dynamics: bool = True) -> KWMPatch:
    """Build a small CPU-friendly KWMPatch with non-zero P/C heads so actions move K during tests."""
    torch.manual_seed(seed)
    cfg = KWMPatchConfig(
        load_encoder=False,
        n_K=4, d_K=16, init_belief_steps=1,
        n_patches=9, visual_dim=8, action_dim=2, frameskip=5, proprio_dim=4,
        perception=PerceptionConfig(d_obs=16, n_glob=2, n_heads=2, d_pos=8, n_proprio=2),
        predictor=PredictorConfig(n_A=2, depth=1, n_heads=2, dropout=0.0, noise_scale=0.0),
        corrector=CorrectorConfig(depth=1, n_heads=2, dropout=0.0, noise_scale=0.0),
        proprio_readout=ProprioReadoutConfig(d_prop=16, depth=1, n_heads=2, dropout=0.0),
        decoder=DecoderConfig(d_dec=16, depth=1, n_heads=2, d_pos=8, dropout=0.0,
                              viz_target_layernorm=viz_target_layernorm, n_plan_patches=n_plan_patches),
        loss=PatchLossConfig(window_len=4, rollout_steps=2, n_rec_patches=4),
    )
    model = KWMPatch(cfg).eval()
    if wake_dynamics:                                         # fresh P/C out_proj are exact zero (identity); wake them for planning tests
        torch.nn.init.normal_(model.predictor.out_proj.weight, std=0.2)
        torch.nn.init.normal_(model.predictor.out_proj.bias, std=0.05)
        torch.nn.init.normal_(model.corrector.out_proj.weight, std=0.2)
        torch.nn.init.normal_(model.corrector.out_proj.bias, std=0.05)
    return model


def _tiny_dino_wm(seed: int = 0) -> DinoWM:
    """Build a small CPU-friendly DinoWM matching the tiny KWMPatch observation dimensions."""
    torch.manual_seed(seed)
    cfg = DinoWMConfig(
        load_encoder=False, n_patches=9, visual_dim=8,
        action_dim=2, frameskip=5, proprio_dim=4,
        action_emb_dim=4, proprio_emb_dim=4,
        history=3, depth=1, heads=2, dim_head=4, mlp_dim=16, dropout=0.0,
    )
    return DinoWM(cfg).eval()


def _random_obs(model, b: int, t: int = 1, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random cached-token observation dict of shape visual (b, t, P, D_v), proprio (b, t, D_p)."""
    g = torch.Generator().manual_seed(seed)
    c = model.cfg
    return {
        "visual": torch.randn(b, t, c.n_patches, c.visual_dim, generator=g),
        "proprio": torch.randn(b, t, c.proprio_dim, generator=g),
    }


# ------------------------------------------------------------------ configs


@pytest.mark.parametrize("bad", [
    {"horizon": 0}, {"opt_steps": 0}, {"topk": 1}, {"num_samples": 10, "topk": 20},
    {"var_scale": 0.0}, {"var_scale": -1.0}, {"alpha": -0.1},
])
def test_belief_cem_config_rejects_invalid_settings(bad):
    """BeliefCEMConfig validates counts, std scale, and non-negative alpha at construction."""
    with pytest.raises(ValueError):
        BeliefCEMConfig(**bad)


def test_n_plan_patches_validation():
    """DecoderConfig and KWMPatchConfig reject non-positive or out-of-range n_plan_patches."""
    with pytest.raises(ValueError, match="n_plan_patches"):
        DecoderConfig(n_plan_patches=0)
    with pytest.raises(ValueError, match="n_plan_patches"):
        KWMPatchConfig(n_patches=9, loss=PatchLossConfig(n_rec_patches=4),
                       decoder=DecoderConfig(n_plan_patches=10))


# ----------------------------------------------------------- model hooks


def test_kwm_patch_encode_goal_and_goal_cost_match_hand_mse():
    """KWMPatch.goal_cost equals visual MSE in visual_target space + alpha * proprio MSE (and skips proprio at alpha=0)."""
    model = _tiny_kwm_patch(seed=1)
    obs_0 = _random_obs(model, b=2, t=1, seed=10)
    obs_g = _random_obs(model, b=2, t=1, seed=20)
    belief = model.init_belief(obs_0, generator=torch.Generator().manual_seed(3))
    goal = model.encode_goal(obs_g)
    assert goal.patch_idx is None and goal.visual.shape == (2, 9, 8) and goal.proprio.shape == (2, 4)

    decoded = model.decode(belief)
    vis_mse = ((decoded["visual"] - model.visual_target(obs_g["visual"][:, 0])) ** 2).mean(dim=(1, 2))
    prop_mse = ((decoded["proprio"] - obs_g["proprio"][:, 0]) ** 2).mean(dim=1)

    assert torch.allclose(model.goal_cost(belief, goal, alpha=1.0), vis_mse + prop_mse, atol=1e-6)
    assert torch.allclose(model.goal_cost(belief, goal, alpha=0.25), vis_mse + 0.25 * prop_mse, atol=1e-6)
    assert torch.allclose(model.goal_cost(belief, goal, alpha=0.0), vis_mse, atol=1e-6)

    # Multi-frame goal input fails loudly instead of silently dropping frames.
    with pytest.raises(ValueError, match="time axis of length 1"):
        model.encode_goal(_random_obs(model, b=2, t=2, seed=30))


def test_kwm_patch_n_plan_patches_subsamples_and_matches_full_decode_slice():
    """n_plan_patches samples M distinct patches shared across candidates and matches slicing full decode."""
    model = _tiny_kwm_patch(seed=2, n_plan_patches=4)
    obs_0 = _random_obs(model, b=3, t=1, seed=11)
    obs_g = _random_obs(model, b=3, t=1, seed=21)
    belief = model.init_belief(obs_0, generator=torch.Generator().manual_seed(4))
    goal = model.encode_goal(obs_g, generator=torch.Generator().manual_seed(5))

    assert goal.patch_idx is not None and goal.patch_idx.shape == (4,)
    assert len(goal.patch_idx.unique()) == 4                         # 4 distinct patches
    assert goal.visual.shape == (3, 4, 8)

    # expand_one and select keep the shared 1D patch_idx intact while batch-indexing visual and proprio.
    exp = goal.expand_one(1, 5)
    assert exp.visual.shape == (5, 4, 8) and exp.proprio.shape == (5, 4) and torch.equal(exp.patch_idx, goal.patch_idx)
    sel = goal.select(torch.tensor([2, 0]))
    assert torch.equal(sel.visual, goal.visual[[2, 0]]) and torch.equal(sel.patch_idx, goal.patch_idx)

    # Decoding only patch_idx must match slicing the full decode (D has no query self-attention).
    full_vis = model.decoder(K=belief.K)                             # (3, 9, 8)
    tgt_vis = model.visual_target(obs_g["visual"][:, 0])[:, goal.patch_idx]
    expected_vis = ((full_vis[:, goal.patch_idx] - tgt_vis) ** 2).mean(dim=(1, 2))
    assert torch.allclose(model.goal_cost(belief, goal, alpha=0.0), expected_vis, atol=1e-5)


def test_dino_wm_encode_goal_and_goal_cost_match_objective_last():
    """DinoWM's belief goal_cost matches DINO-WM's objective_last to float precision."""
    model = _tiny_dino_wm(seed=3)
    obs_0 = _random_obs(model, b=2, t=1, seed=12)
    obs_g = _random_obs(model, b=2, t=1, seed=22)
    act = torch.randn(2, 3, model.cfg.model_action_dim)

    z_pred, _ = model.rollout(obs_0, act)
    z_goal = model.encode_obs(obs_g)

    belief = model.init_belief(obs_0)
    for j in range(act.shape[1]):
        belief = model.predict(belief, act[:, j])
    goal = model.encode_goal(obs_g)

    for alpha in (1.0, 0.5, 0.0):
        expected = objective_last(z_pred, z_goal, alpha=alpha)
        got = model.goal_cost(belief, goal, alpha=alpha)
        assert torch.allclose(got, expected, atol=1e-5), f"mismatch at alpha={alpha}"

    with pytest.raises(ValueError, match="time axis of length 1"):
        model.encode_goal(_random_obs(model, b=2, t=2, seed=32))


# --------------------------------------------------------------------- CEM


def test_belief_cem_lowers_cost_on_kwm_patch_and_is_reproducible():
    """CEM lowers terminal goal_cost on KWMPatch for a reachable imagined goal and reproduces with a seed."""
    model = _tiny_kwm_patch(seed=4, viz_target_layernorm=False)
    obs_0 = _random_obs(model, b=2, t=1, seed=13)
    belief_0 = model.init_belief(obs_0, generator=torch.Generator().manual_seed(7))

    # Build a goal directly from an imagined rollout of P so a low-cost solution exists.
    true_act = torch.randn(2, 4, model.cfg.model_action_dim, generator=torch.Generator().manual_seed(8))
    b_tgt = belief_0
    for j in range(true_act.shape[1]):
        b_tgt = model.predict(b_tgt, true_act[:, j])
    decoded_tgt = model.decode(b_tgt)
    obs_goal = {"visual": decoded_tgt["visual"][:, None], "proprio": decoded_tgt["proprio"][:, None]}
    goal = model.encode_goal(obs_goal)

    cfg = BeliefCEMConfig(horizon=4, num_samples=48, topk=6, opt_steps=6, alpha=1.0)
    mu, history = plan_belief_cem(model, belief_0, goal, cfg, generator=torch.Generator().manual_seed(0))
    assert mu.shape == (2, 4, 10)
    assert history[-1] < history[0]                                  # optimization reduced mean best cost

    def _terminal_cost(actions: torch.Tensor) -> torch.Tensor:
        b = belief_0
        for j in range(actions.shape[1]):
            b = model.predict(b, actions[:, j])
        return model.goal_cost(b, goal, alpha=cfg.alpha)

    assert (_terminal_cost(mu) < _terminal_cost(torch.zeros_like(mu))).all()  # planned actions beat doing nothing

    # Same seed gives the exact same plan.
    mu2, history2 = plan_belief_cem(model, belief_0, goal, cfg, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(mu, mu2) and history == history2


@pytest.mark.parametrize("batch_goals", [False, True])
@pytest.mark.parametrize("rollout_batch_size", [None, 1, 7, 25])
def test_belief_cem_batching_and_chunking_are_numerically_identical(batch_goals, rollout_batch_size):
    """batch_goals and rollout_batch_size only change throughput, never the planned actions."""
    model = _tiny_kwm_patch(seed=5, n_plan_patches=5)
    obs_0 = _random_obs(model, b=3, t=1, seed=14)
    obs_g = _random_obs(model, b=3, t=1, seed=24)
    belief_0 = model.init_belief(obs_0, generator=torch.Generator().manual_seed(1))
    goal = model.encode_goal(obs_g, generator=torch.Generator().manual_seed(2))
    cfg = BeliefCEMConfig(horizon=3, num_samples=10, topk=3, opt_steps=3)

    ref, ref_hist = plan_belief_cem(model, belief_0, goal, cfg, generator=torch.Generator().manual_seed(42),
                                    rollout_batch_size=None, batch_goals=False)
    got, got_hist = plan_belief_cem(model, belief_0, goal, cfg, generator=torch.Generator().manual_seed(42),
                                    rollout_batch_size=rollout_batch_size, batch_goals=batch_goals)
    assert torch.allclose(got, ref, atol=1e-5)
    assert np.allclose(got_hist, ref_hist, atol=1e-5)


@pytest.mark.parametrize("kv_cache", [False, True])
def test_belief_cem_matches_dino_wm_cem_on_dino_wm(kv_cache):
    """On DinoWM from one start frame, plan_belief_cem reproduces dino_wm.planning.plan_cem identically."""
    model = _tiny_dino_wm(seed=6)
    model._kv_cache = kv_cache
    obs_0 = _random_obs(model, b=2, t=1, seed=15)
    obs_g = _random_obs(model, b=2, t=1, seed=25)
    d_cfg = CEMConfig(horizon=5, num_samples=16, topk=4, opt_steps=4, var_scale=1.0, alpha=1.0)
    b_cfg = BeliefCEMConfig(horizon=5, num_samples=16, topk=4, opt_steps=4, var_scale=1.0, alpha=1.0)

    mu_dino, hist_dino = plan_dino_cem(model, obs_0, obs_g, d_cfg, generator=torch.Generator().manual_seed(99))
    belief_0 = model.init_belief(obs_0)
    goal = model.encode_goal(obs_g)
    calls = 0
    orig_rb = model.rollout_belief

    def _count_rb(b, a):
        nonlocal calls
        calls += 1
        return orig_rb(b, a)

    model.rollout_belief = _count_rb
    mu_belief, hist_belief = plan_belief_cem(model, belief_0, goal, b_cfg, generator=torch.Generator().manual_seed(99))

    assert calls > 0                                                 # plan_belief_cem took DinoWM's KV-cached fast path
    assert torch.allclose(mu_belief, mu_dino, atol=1e-5)
    assert np.allclose(hist_belief, hist_dino, atol=1e-5)


@pytest.mark.parametrize("n_init", [1, 2, 3])
@pytest.mark.parametrize("kv_cache", [False, True])
def test_dino_wm_rollout_belief_matches_step_by_step_predict(n_init, kv_cache):
    """DinoWM.rollout_belief matches looping predict() for any history length 1..3 and leaves input belief untouched."""
    model = _tiny_dino_wm(seed=11)
    model._kv_cache = kv_cache
    obs = _random_obs(model, b=2, t=n_init, seed=31)
    belief = model.init_belief(obs)
    # Simulate an MPC belief with real past actions on frames 0..n_init-2.
    for t in range(n_init - 1):
        obs_t = {k: v[:, t + 1 : t + 2] for k, v in obs.items()}
        act_t = torch.randn(2, model.cfg.model_action_dim, generator=torch.Generator().manual_seed(40 + t))
        belief = model.correct(model.predict(belief, act_t), obs_t)
    z_before = belief.z.clone()

    actions = torch.randn(2, 5, model.cfg.model_action_dim, generator=torch.Generator().manual_seed(50))
    fast = model.rollout_belief(belief, actions)
    step = belief
    for j in range(actions.shape[1]):
        step = model.predict(step, actions[:, j])

    assert torch.equal(belief.z, z_before)                           # caller's belief is never mutated
    assert torch.allclose(fast.z, step.z, atol=1e-5)
    assert torch.equal(model.rollout_belief(belief, actions[:, :0]).z, z_before)


def test_belief_cem_warm_start_early_stop_progress_and_errors():
    """Warm starts, early_stop, PlanReporter progress callbacks, and invalid inputs behave cleanly."""
    model = _tiny_kwm_patch(seed=7)
    obs = _random_obs(model, b=2, t=1, seed=16)
    belief = model.init_belief(obs, generator=torch.Generator().manual_seed(1))
    goal = model.encode_goal(obs)
    cfg = BeliefCEMConfig(horizon=5, num_samples=8, topk=2, opt_steps=4)

    events = []
    reporter = PlanReporter("[test] open_loop")
    calls = []

    def _progress(d):
        events.append(d)
        reporter(d)

    warm = torch.ones(2, 2, 10)
    mu, history = plan_belief_cem(
        model, belief, goal, cfg, init_actions=warm, progress=_progress,
        early_stop=lambda m: calls.append(m.clone()) or True,
    )
    reporter.close()
    assert mu.shape == (2, 5, 10) and len(history) == 1 and len(calls) == 1
    assert "start" in events[0] and "early_stop" in events[-1]
    assert torch.equal(warm, torch.ones(2, 2, 10))                   # caller's warm-start tensor was not mutated

    with pytest.raises(ValueError, match="rollout_batch_size"):
        plan_belief_cem(model, belief, goal, cfg, rollout_batch_size=0)
    with pytest.raises(ValueError, match="more than horizon"):
        plan_belief_cem(model, belief, goal, cfg, init_actions=torch.zeros(2, 6, 10))
    with pytest.raises(ValueError, match="batch size"):
        plan_belief_cem(model, belief, goal, cfg, init_actions=torch.zeros(1, 2, 10))


# --------------------------------------------------------------------- MPC


class _ToyBeliefEnv:
    """Fake BeliefPlanningEnv returning deterministic step observations and configurable per-episode success."""

    def __init__(self, model, n: int, succeed_at: list[int], expected_taken: int):
        """succeed_at[i]: 1-based replan index when episode i first succeeds."""
        self.model, self.n, self.succeed_at, self.expected_taken = model, n, succeed_at, expected_taken
        self.calls = 0
        self.executed: list[torch.Tensor] = []

    def execute_steps(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Record executed actions and return one synthetic observation frame per executed chunk."""
        assert actions.shape == (self.n, self.expected_taken, self.model.cfg.model_action_dim)
        self.calls += 1
        self.executed.append(actions.clone())
        return _random_obs(self.model, self.n, t=self.expected_taken, seed=100 + self.calls)

    def success(self) -> np.ndarray:
        """Episode i succeeds once calls >= succeed_at[i]."""
        return np.array([self.calls >= s for s in self.succeed_at], dtype=bool)


def test_belief_mpc_filters_every_executed_chunk_and_handles_sticky_success():
    """plan_belief_mpc updates belief with predict+correct on every chunk, carries it across replans, and zeros solved episodes."""
    model = _tiny_kwm_patch(seed=8)
    obs_0 = _random_obs(model, b=2, t=1, seed=17)
    obs_g = _random_obs(model, b=2, t=1, seed=27)
    cfg = BeliefCEMConfig(horizon=4, num_samples=8, topk=2, opt_steps=1)

    # Wrap init_belief / encode_goal / correct to count exact calls during MPC.
    counts = {"init": 0, "goal": 0, "correct": 0}
    orig_init, orig_goal, orig_correct = model.init_belief, model.encode_goal, model.correct
    model.init_belief = lambda o, generator=None: (counts.__setitem__("init", counts["init"] + 1) or orig_init(o, generator=generator))
    model.encode_goal = lambda o, generator=None: (counts.__setitem__("goal", counts["goal"] + 1) or orig_goal(o, generator=generator))
    model.correct = lambda b, o: (counts.__setitem__("correct", counts["correct"] + 1) or orig_correct(b, o))

    # Episode 0 solves on replan 1; episode 1 solves on replan 3; n_taken_actions=2 < horizon=4 tests warm start too.
    env = _ToyBeliefEnv(model, n=2, succeed_at=[1, 3], expected_taken=2)
    out = plan_belief_mpc(model, env, obs_0, obs_g, cfg, n_taken_actions=2, max_replans=5,
                          generator=torch.Generator().manual_seed(0))

    assert out["success"].all() and out["replans"] == 3
    assert np.array_equal(out["replans_to_success"], [1.0, 3.0])
    assert out["plans"].shape == (3, 2, 4, 10)
    assert counts["init"] == 1 and counts["goal"] == 1               # initialized and goal-encoded once
    assert counts["correct"] == 3 * 2                                # 2 executed chunks x 3 replans = 6 corrections
    # Episode 0 solved on replan 1, so on replans 2 and 3 it received the normalized zero env action.
    assert torch.allclose(env.executed[1][0, 0], env.executed[2][0, 0])
    assert not torch.allclose(env.executed[1][0], torch.from_numpy(out["plans"][1, 0, :2]))

    # Respects max_replans cap when episodes never succeed.
    env_cap = _ToyBeliefEnv(model, n=2, succeed_at=[99, 99], expected_taken=2)
    out_cap = plan_belief_mpc(model, env_cap, obs_0, obs_g, cfg, n_taken_actions=2, max_replans=2)
    assert not out_cap["success"].any() and out_cap["replans"] == 2
    assert np.isinf(out_cap["replans_to_success"]).all()


def test_belief_mpc_carries_multi_frame_history_on_dino_wm():
    """Running DinoWM inside plan_belief_mpc grows DinoWMBelief up to history=3 real frames via predict+correct."""
    model = _tiny_dino_wm(seed=9)
    obs_0 = _random_obs(model, b=1, t=1, seed=18)
    obs_g = _random_obs(model, b=1, t=1, seed=28)
    cfg = BeliefCEMConfig(horizon=3, num_samples=6, topk=2, opt_steps=1)

    seen_frames = []
    orig_correct = model.correct

    def _track_correct(b, o):
        updated = orig_correct(b, o)
        seen_frames.append(updated.n_frames)
        return updated

    model.correct = _track_correct
    env = _ToyBeliefEnv(model, n=1, succeed_at=[99], expected_taken=2)
    out = plan_belief_mpc(model, env, obs_0, obs_g, cfg, n_taken_actions=2, max_replans=2)
    assert out["replans"] == 2
    # Start at 1 frame -> after chunk 1: 2 frames -> after chunk 2: 3 frames -> stays capped at history=3.
    assert seen_frames == [2, 3, 3, 3]


def test_belief_mpc_rejects_bad_n_taken_and_wrong_env_frames():
    """Invalid n_taken_actions or mismatched execute_steps frame count raise ValueError."""
    model = _tiny_kwm_patch(seed=10)
    obs = _random_obs(model, b=1, t=1, seed=19)
    cfg = BeliefCEMConfig(horizon=3, num_samples=6, topk=2, opt_steps=1)

    env = _ToyBeliefEnv(model, n=1, succeed_at=[1], expected_taken=1)
    with pytest.raises(ValueError, match="n_taken_actions"):
        plan_belief_mpc(model, env, obs, obs, cfg, n_taken_actions=0)
    with pytest.raises(ValueError, match="n_taken_actions"):
        plan_belief_mpc(model, env, obs, obs, cfg, n_taken_actions=4)

    class _BadEnv:
        def execute_steps(self, actions):
            return _random_obs(model, 1, t=1, seed=1)                # wrong: returns 1 frame when 2 chunks executed

        def success(self):
            return np.array([False])

    with pytest.raises(ValueError, match="execute_steps returned 1 frames for 2"):
        plan_belief_mpc(model, _BadEnv(), obs, obs, cfg, n_taken_actions=2, max_replans=1)


# ----------------------------------------------------------- reproducibility


def test_per_goal_generators_make_init_belief_and_cem_batch_size_invariant():
    """Per-goal generator lists give identical K_0 and CEM plans whether run as B=3 or B=1."""
    model = _tiny_kwm_patch(seed=12, n_plan_patches=5)
    obs_0 = _random_obs(model, b=3, t=1, seed=41)
    obs_g = _random_obs(model, b=3, t=1, seed=42)
    cfg = BeliefCEMConfig(horizon=3, num_samples=10, topk=3, opt_steps=3)

    init_gens = [torch.Generator().manual_seed(100 + i) for i in range(3)]
    cem_gens = [torch.Generator().manual_seed(200 + i) for i in range(3)]
    belief_all = model.init_belief(obs_0, generator=init_gens)
    goal_all = model.encode_goal(obs_g, generator=torch.Generator().manual_seed(300))
    mu_all, _ = plan_belief_cem(model, belief_all, goal_all, cfg, generator=cem_gens, batch_goals=True)

    # Running goal 2 alone (B=1) with goal 2's generators matches index 2 of the batched run.
    obs_0_2 = {k: v[2:3] for k, v in obs_0.items()}
    obs_g_2 = {k: v[2:3] for k, v in obs_g.items()}
    belief_2 = model.init_belief(obs_0_2, generator=[torch.Generator().manual_seed(102)])
    goal_2 = model.encode_goal(obs_g_2, generator=torch.Generator().manual_seed(300))
    mu_2, _ = plan_belief_cem(model, belief_2, goal_2, cfg,
                              generator=[torch.Generator().manual_seed(202)], batch_goals=False)

    assert torch.allclose(belief_2.K[0], belief_all.K[2], atol=1e-5)
    assert torch.allclose(mu_2[0], mu_all[2], atol=1e-5)

    # Mismatched generator sequence length fails loudly.
    with pytest.raises(ValueError, match="expected 3 generators"):
        model.init_belief(obs_0, generator=[torch.Generator().manual_seed(1)])
    with pytest.raises(ValueError, match="expected 3 generators"):
        plan_belief_cem(model, belief_all, goal_all, cfg, generator=[torch.Generator().manual_seed(1)])


def test_predictor_corrector_and_decode_random_patches_generators_are_reproducible():
    """Explicit generators make train-time P/C noise and random patch subsampling repeatable."""
    model = _tiny_kwm_patch(seed=13)
    model.predictor.noise_scale = 0.1
    model.corrector.noise_scale = 0.1
    model.train()

    obs = _random_obs(model, b=2, t=1, seed=43)
    obs_t = {k: v[:, 0] for k, v in obs.items()}
    K = model.init_belief(obs, generator=torch.Generator().manual_seed(5)).K
    a = torch.randn(2, model.cfg.model_action_dim)

    p1 = model.predictor(K, a, generator=torch.Generator().manual_seed(10))
    p2 = model.predictor(K, a, generator=torch.Generator().manual_seed(10))
    p3 = model.predictor(K, a, generator=torch.Generator().manual_seed(11))
    assert torch.equal(p1, p2) and not torch.equal(p1, p3)

    c1, _, _ = model.corrector(K, obs_t, generator=torch.Generator().manual_seed(20))
    c2, _, _ = model.corrector(K, obs_t, generator=torch.Generator().manual_seed(20))
    c3, _, _ = model.corrector(K, obs_t, generator=torch.Generator().manual_seed(21))
    assert torch.equal(c1, c2) and not torch.equal(c1, c3)

    v1, t1 = model.decode_random_patches(K[:, None], obs["visual"], generator=torch.Generator().manual_seed(30))
    v2, t2 = model.decode_random_patches(K[:, None], obs["visual"], generator=torch.Generator().manual_seed(30))
    v3, _ = model.decode_random_patches(K[:, None], obs["visual"], generator=torch.Generator().manual_seed(31))
    assert torch.equal(v1, v2) and torch.equal(t1, t2) and not torch.equal(v1, v3)
