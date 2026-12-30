"""End-to-end tests of the Push-T pipeline: env, dataset, cache, train, eval.

All on CPU with a fake pusht_noise dataset rendered by the real simulator
(conftest.fake_pusht) and a tiny stand-in for DINOv2 (conftest.fake_dino).

Run just this file with ``uv run pytest tests/test_pipeline.py``, or one test
with ``-k test_cache_round_trip``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from kwm.config.schema import register_schemas
from kwm.data.cache import build_cache
from kwm.data.datasets import PushTTrajectories, PushTWindows
from kwm.envs.base import make_env
from kwm.envs.pusht import PushTEnv
from kwm.data.pusht import PUSHT_STATS
from kwm.models.dino_wm.encoder import DinoV2Encoder
from kwm.models.kwm_patch import KWMPatch
from kwm.suites.common import denormalize_actions, sample_goal_segments

from .conftest import ROOT, FakeDino

# Hydra overrides that shrink DINO-WM to a few hundred parameters, so training
# and planning take seconds on CPU. visual_dim=8 matches FakeDino's tokens.
TINY_MODEL = ["model.visual_dim=8", "model.depth=1", "model.heads=2", "model.dim_head=4", "model.mlp_dim=16",
              "model.dropout=0.0"]
# The same for K-WM-Patch: 4 knowledge tokens of width 16, one-block transformers, and a
# 5-frame window (25 env steps, which fits the fake 40-step episodes) with 2-step rollouts.
TINY_KWM_PATCH = ["model.visual_dim=8", "model.n_K=4", "model.d_K=16", "model.init_belief_steps=1",
                "model.perception.d_obs=16", "model.perception.n_glob=2", "model.perception.n_heads=2",
                "model.perception.d_pos=8", "model.perception.n_proprio=2",
                "model.predictor.depth=1", "model.predictor.n_heads=2",
                "model.corrector.depth=1", "model.corrector.n_heads=2",
                "model.proprio_readout.d_prop=16", "model.proprio_readout.depth=1", "model.proprio_readout.n_heads=2",
                "model.decoder.d_dec=16", "model.decoder.depth=1", "model.decoder.n_heads=2", "model.decoder.d_pos=8",
                "model.loss.window_len=5", "model.loss.rollout_steps=2", "model.loss.n_rec_patches=4"]
# The same for K-WM-Lp: 4 knowledge tokens of width 16, d_target=12, 2 pooling queries, and 16 RDMReg slices.
TINY_KWM_LP = ["model.visual_dim=8", "model.n_K=4", "model.d_K=16", "model.d_target=12", "model.init_belief_steps=1",
               "model.perception.d_obs=16", "model.perception.n_glob=2", "model.perception.n_heads=2",
               "model.perception.d_pos=8", "model.perception.n_proprio=2",
               "model.predictor.depth=1", "model.predictor.n_heads=2",
               "model.corrector.depth=1", "model.corrector.n_heads=2",
               "model.proprio_readout.d_prop=16", "model.proprio_readout.depth=1", "model.proprio_readout.n_heads=2",
               "model.target_encoder.d_obs=16", "model.target_encoder.d_pos=8",
               "model.target_encoder.n_queries=2", "model.target_encoder.d_enc=16", "model.target_encoder.depth=1",
               "model.target_encoder.n_heads=2", "model.target_encoder.d_proj=24",
               "model.obs_head.n_queries=2", "model.obs_head.d_head=16", "model.obs_head.depth=1",
               "model.obs_head.n_heads=2", "model.rdmreg.n_slices=16",
               "model.loss.window_len=5", "model.loss.rollout_steps=2"]
# A CEM with 6 candidates, 2 elites and 2 iterations: checks the plumbing, not the plans.
TINY_CEM = ["planner.num_samples=6", "planner.topk=2", "planner.opt_steps=2"]


def compose_cfg(config_name: str, overrides: list[str]):
    """Compose configs/<config_name>.yaml with command-line style overrides, without running Hydra's main."""
    register_schemas()  # the typed schemas must be in the ConfigStore before composing
    # Point Hydra at configs/ for this block
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(config_name=config_name, overrides=overrides)


# --------------------------------------------------------------------- env


def test_env_is_deterministic_and_renders_224():
    """Same start state and actions give identical states and frames, whatever the seed, and the T moves."""
    env = PushTEnv()
    init = np.array([256.0, 230.0, 256.0, 300.0, 0.3, 0.0, 0.0])  # pusher just above the T
    acts = np.tile([[0.05, 0.3]], (20, 1))                        # 20 steps of pushing down (5 px right, 30 px down each)
    obs1, states1 = env.rollout(1, init, acts)                    # seed 1...
    # ...and seed 5 on a new env: the physics must not depend on either
    obs2, states2 = PushTEnv().rollout(5, init, acts)
    # 20 actions -> 21 frames
    assert obs1["visual"].shape == (21, 224, 224, 3) and obs1["visual"].dtype == np.uint8
    assert obs1["proprio"].shape == (21, 4) and states1.shape == (21, 7)
    assert np.array_equal(states1, states2) and np.array_equal(obs1["visual"], obs2["visual"])
    assert np.abs(states1[-1, 2:5] - init[2:5]).max() > 1.0, "the pusher should have moved the T"


def test_success_test_matches_dino_wm():
    """eval_state: position norm < 20 and angle < pi / 9, with angles wrapping around 2 pi."""
    g = np.array([100.0, 100.0, 200.0, 200.0, 0.1, 0.0, 0.0])  # a goal state
    ok = g + np.array([5, 5, 5, 5, 0.3, 50, 50])               # pos norm 10, angle 0.3 < pi/9, velocity ignored
    far = g + np.array([15, 15, 0, 0, 0, 0, 0])                # pos norm 21.2
    turned = g.copy(); turned[4] = 0.1 + 0.4                   # angle > pi/9
    wrapped = g.copy(); wrapped[4] = 0.1 + 2 * np.pi - 0.05    # angle wraps around
    assert PushTEnv.eval_state(g, ok)["success"]
    assert not PushTEnv.eval_state(g, far)["success"]
    assert not PushTEnv.eval_state(g, turned)["success"]
    assert PushTEnv.eval_state(g, wrapped)["success"]


def test_batch_env_rollout_matches_single():
    """SerialBatchEnv stacks per-episode results along a new batch axis, unchanged."""
    env = make_env({"name": "pusht"}, 2)                       # a batch of 2 boards
    init = np.array([[200.0, 200, 256, 300, 0, 0, 0], [300.0, 300, 256, 300, 1, 0, 0]])
    acts = np.random.default_rng(0).normal(0, 0.2, (2, 5, 2))  # (B, T, A) random pushes
    obs, states = env.rollout([1, 2], init, acts)
    _, single = PushTEnv().rollout(2, init[1], acts[1])        # episode 1 on its own, for comparison
    assert obs["visual"].shape == (2, 6, 224, 224, 3)          # (B, T + 1, H, W, 3)
    assert np.array_equal(states[1], single)


# ----------------------------------------------------------------- dataset


def test_dataset_normalizes_like_dino_wm(fake_pusht):
    """Actions are /100 then z-scored, and proprio z-scores back to the raw agent position."""
    trajs = PushTTrajectories(fake_pusht / "train")
    raw_states = torch.load(fake_pusht / "train" / "states.pth")  # straight from disk, unnormalized
    raw_acts = torch.load(fake_pusht / "train" / "rel_actions.pth")
    assert trajs.states.shape[-1] == 7 and trajs.proprio.shape[-1] == 4
    # The normalization, by hand
    expected = (raw_acts / 100 - PUSHT_STATS["action_mean"]) / PUSHT_STATS["action_std"]
    assert torch.allclose(trajs.actions, expected)
    assert torch.allclose(trajs.proprio[..., :2] * PUSHT_STATS["proprio_std"][:2] + PUSHT_STATS["proprio_mean"][:2],
                          raw_states[..., :2], atol=1e-3)


def test_windows_from_video(fake_pusht):
    """Window count, shapes, and that frame i's action is env actions 5i..5i+4 concatenated."""
    trajs = PushTTrajectories(fake_pusht / "train")
    windows = PushTWindows(trajs, num_frames=4, frameskip=5)            # DINO-WM's window: 4 frames, 5 steps apart
    assert len(windows) == 3 * (40 - 20 + 1)                            # 3 episodes x (length - span + 1) start offsets
    item = windows[0]                                                   # episode 0, starting at env step 0
    assert item["obs"]["visual"].shape == (4, 3, 224, 224)              # images, since there is no cache
    assert item["action"].shape == (4, 10)
    # The 10-dim action of frame 0 is env actions 0..4 concatenated.
    assert torch.allclose(item["action"][0], trajs.actions[0, 0:5].reshape(-1))
    assert torch.equal(item["state"], trajs.states[0, [0, 5, 10, 15]])  # frames are every 5th env step


def test_read_video_subset_matches_full(fake_pusht):
    """Decoding only requested frames matches slicing the full decoded video bit-for-bit."""
    from kwm.data.datasets import read_video

    video_path = fake_pusht / "train" / "obses" / "episode_000.mp4"
    full = read_video(video_path)
    frames = np.array([0, 5, 10, 15])
    assert np.array_equal(read_video(video_path, frames=frames), full[frames])


def test_cache_round_trip(fake_pusht, tmp_path):
    """Cached .npy tokens equal encoding the video on the fly (up to float16 rounding), and reruns skip done episodes."""
    enc = DinoV2Encoder(backbone=FakeDino())                             # the real encoder wrapper around the fake backbone
    assert build_cache(fake_pusht, tmp_path, enc, batch_size=16) == 5    # 3 train + 2 val episodes written
    assert build_cache(fake_pusht, tmp_path, enc) == 0                   # already cached
    tokens = np.load(tmp_path / "val" / "episode_00001.npy", mmap_mode="r")  # memory-mapped cached episode
    # Every env step, 196 patches, FakeDino width, half precision
    assert tokens.shape == (40, 196, 8) and tokens.dtype == np.float16

    # Window 3 from the cache...
    from_cache = PushTWindows(PushTTrajectories(fake_pusht / "val", cache_dir=tmp_path))[3]
    from_video = PushTWindows(PushTTrajectories(fake_pusht / "val"))[3]  # ...and the same window from video
    assert from_cache["obs"]["visual"].shape == (4, 196, 8)
    # Equal up to float16 rounding
    assert torch.allclose(from_cache["obs"]["visual"], enc(from_video["obs"]["visual"]), atol=1e-2)


def test_incomplete_cache_fails_when_the_split_is_loaded(fake_pusht, tmp_path):
    """A missing, unreadable or too-short cached episode raises at construction; data.n_episodes can cap the check."""
    build_cache(fake_pusht, tmp_path, DinoV2Encoder(backbone=FakeDino()), episodes=2)  # first 2 of 3 train episodes
    with pytest.raises(FileNotFoundError, match=r"1 missing \(first \[2\]\)"):
        PushTTrajectories(fake_pusht / "train", cache_dir=tmp_path)           # episode 2 was never cached
    assert len(PushTTrajectories(fake_pusht / "train", cache_dir=tmp_path, n_episodes=2)) == 2  # only the cached ones

    (tmp_path / "train" / "episode_00001.npy").write_bytes(b"not a npy")      # e.g. a corrupted copy
    with pytest.raises(FileNotFoundError, match=r"1 unreadable \(first \[1\]\)"):
        PushTTrajectories(fake_pusht / "train", cache_dir=tmp_path, n_episodes=2)

    np.save(tmp_path / "train" / "episode_00001.npy", np.zeros((39, 196, 8), np.float16))  # 39 of 40 frames
    with pytest.raises(FileNotFoundError, match=r"1 with fewer frames than the episode \(first \[1\]\)"):
        PushTTrajectories(fake_pusht / "train", cache_dir=tmp_path, n_episodes=2)


def test_train_fails_before_the_first_step_on_a_partial_cache(fake_pusht, tmp_path, monkeypatch):
    """train() with data.use_cache=true raises while building the datasets, so no run starts on a partial cache."""
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()), episodes=1)
    monkeypatch.chdir(tmp_path)                                               # the run folder lands in tmp_path
    cfg = compose_cfg("train", [f"data.root={fake_pusht}", "data.use_cache=true", f"data.cache={tmp_path / 'cache'}",
                                "model.load_encoder=false", "train.steps=1", "train.batch_size=2",
                                "train.num_workers=0", "train.device=cpu", *TINY_MODEL])
    with pytest.raises(FileNotFoundError, match="kwm.data.cache"):            # the message says how to fix it
        train(cfg)
    assert not list(tmp_path.rglob("metrics.jsonl"))                          # not a single step was logged


def test_val_subset_is_seeded_shuffled_and_capped(fake_pusht):
    """fixed_val_subset: same seed -> same windows in the same order, new seed -> new ones, capped at n_batches x batch_size."""
    from kwm.train import fixed_val_subset

    windows = PushTWindows(PushTTrajectories(fake_pusht / "val"))             # 2 episodes x 21 offsets = 42 windows
    a = fixed_val_subset(windows, seed=0, n_batches=2, batch_size=8)
    assert a.indices == fixed_val_subset(windows, seed=0, n_batches=2, batch_size=8).indices  # repeatable
    assert a.indices != fixed_val_subset(windows, seed=1, n_batches=2, batch_size=8).indices  # tied to the seed
    assert len(a) == 16 and len(set(a.indices)) == 16                         # 2 batches of 8, no repeats
    assert a.indices[:8] == fixed_val_subset(windows, seed=0, n_batches=1, batch_size=8).indices  # a prefix of the same shuffle
    assert sorted(fixed_val_subset(windows, seed=0, n_batches=None, batch_size=8).indices) == list(range(42))  # null = all
    assert len({windows.slices[k][0] for k in a.indices[:8]}) == 2            # the first batch mixes both episodes
    with pytest.raises(ValueError, match="val_batches"):
        fixed_val_subset(windows, seed=0, n_batches=-1, batch_size=8)


# -------------------------------------------------------------- goals


def test_goal_sampling_follows_dino_wm_random_order(fake_pusht):
    """Goals use Python's random in DINO-WM's order: episode id, then offset, per goal."""
    trajs = PushTTrajectories(fake_pusht / "val")
    random.seed(99)                       # DINO-WM's planning seed
    # The function under test
    states, actions = sample_goal_segments(trajs, n_goals=3, traj_len=26, frameskip=5, goal_h=5)
    random.seed(99)                       # replay the same random stream by hand
    expected = []
    for _ in range(3):
        tid = random.randint(0, 1)        # episode (the fake val split has 2)
        off = random.randint(0, 40 - 26)  # offset, so 26 steps fit in a 40-step episode
        expected.append(trajs.states[tid, off].numpy())
    assert np.allclose(states, np.stack(expected)) and actions.shape == (3, 25, 2)


def test_denormalize_inverts_dataset_normalization(fake_pusht):
    """Model actions -> env units recovers rel_actions / 100 exactly."""
    trajs = PushTTrajectories(fake_pusht / "train")
    a = trajs.actions[0, :10]  # 10 normalized env actions, (10, 2)
    # As 2 model steps of 10 dims, then back
    env_units = denormalize_actions(a.reshape(1, 2, 10), frameskip=5)[0]
    # Pixels -> dataset units
    raw = torch.load(fake_pusht / "train" / "rel_actions.pth")[0, :10].numpy() / 100
    assert np.allclose(env_units, raw, atol=1e-6)


# ------------------------------------------------------- train and eval


def test_train_then_eval_from_run_folder(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """Train a tiny DINO-WM for 3 steps, then rebuild it from the run folder and run both plan modes.

    This is the closest thing to a full end-to-end check: config -> registry ->
    data -> train loop -> run folder -> load_run -> plan suite -> results JSON.
    """
    from kwm.eval import evaluate
    from kwm.train import train

    # Outside Hydra's main there is no run folder, so output_dir() is the cwd: point it at tmp_path.
    monkeypatch.chdir(tmp_path)
    cfg = compose_cfg("train", ["experiment=dino_wm_pusht", f"data.root={fake_pusht}", "train.steps=3",
                                "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                "train.log_every=1", "train.device=cpu", *TINY_MODEL])
    out = train(cfg)                                          # 3 optimizer steps, then validation and a checkpoint
    assert np.isfinite(out["val_z_loss"])
    assert (tmp_path / "config.yaml").exists() and (tmp_path / "checkpoints" / "last.pt").exists()
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()  # one JSON object per line
    assert json.loads(lines[0])["step"] == 1
    saved = torch.load(tmp_path / "checkpoints" / "last.pt")  # the run checkpoint
    assert not any(k.startswith("encoder.") for k in saved["model"])  # frozen DINOv2 is not saved

    ecfg = compose_cfg("eval", [f"run={tmp_path}", "suite=plan", "planner=dino_wm_cem", "suite.n_goals=2",
                                "suite.max_replans=2", f"results_dir={tmp_path / 'results'}", "device=cpu", *TINY_CEM])
    res = evaluate(ecfg)                                      # rebuilds the model from the run folder, then runs the plan suite
    for mode in ("open_loop", "mpc"):                         # both modes ran and gave sane numbers
        assert 0.0 <= res[mode]["success_rate"] <= 1.0
        assert len(res[mode]["success"]) == 2
    assert 1 <= res["mpc"]["replans"] <= 2                    # the cap of 2 was respected
    assert res["perf"]["precision"] == "fp32" and res["perf"]["attention"] == "sdpa" and res["perf"]["compile"] is False
    # model.* overrides on the command line apply on top of the run's saved config.
    from kwm.runs import load_run
    _, tweaked = load_run(tmp_path, overrides=["model.dropout=0.2"])
    assert tweaked.cfg.dropout == 0.2
    with pytest.raises(Exception, match="dpeth"):              # and are checked like any model setting
        load_run(tmp_path, overrides=["model.dpeth=4"])
    folder = Path(res["episodes_dir"])                        # results/<name>_plan_<time>/ holds JSON, config, episodes and media
    (json_path,) = (tmp_path / "results").glob("*/results.json")
    assert json_path == folder / "results.json"
    saved_eval_cfg = OmegaConf.load(folder / "config.yaml")
    assert saved_eval_cfg.model.name == "dino_wm" and saved_eval_cfg.suite.name == "plan"
    # One episode per goal and mode
    assert sorted(p.name for p in folder.glob("*.npz")) == [f"goal{i:02d}_{m}.npz" for i in (0, 1) for m in ("mpc", "open_loop")]
    check_saved_episode(folder / "goal01_mpc.npz", res["mpc"], 1, frameskip=5)
    check_saved_episode(folder / "goal00_open_loop.npz", res["open_loop"], 0, frameskip=5)
    # ...and the viz suite's video and summary image beside each one, the same size as suite=viz's.
    import av
    import cv2
    for ext in ("mp4", "png"):
        assert sorted(p.name for p in folder.glob(f"*.{ext}")) == [f"goal{i:02d}_{m}.{ext}" for i in (0, 1) for m in ("mpc", "open_loop")]
    with av.open(str(folder / "goal01_open_loop.mp4")) as f:  # the video decodes: start + 25 env steps + 1 s held at 10 fps
        frames = list(f.decode(video=0))
    assert (frames[0].width, frames[0].height) == (2 * 2 * 224, 2 * 224 + 40) and len(frames) == 25 + 1 + 10
    assert cv2.imread(str(folder / "goal00_mpc.png")).shape == (2 * 224 + 40, 3 * 2 * 224, 3)  # start | final | goal


def check_saved_episode(path: Path, res: dict, i: int, frameskip: int) -> None:
    """A saved episode is consistent with the results JSON and replays to exactly its own states."""
    from kwm.suites.episodes import load_episode, replay

    ep = load_episode(path)
    assert ep["goal_index"] == i and ep["success"] == res["success"][i]
    assert np.isclose(ep["state_dist"], res["state_dist"][i])
    r = len(ep["replan_starts"])                                  # one per replan (1 for open loop)
    assert ep["plans"].shape == (r, 5, 2 * frameskip) and ep["plans_env"].shape == (r, 5 * frameskip, 2)
    assert list(ep["replan_starts"]) == [k * 5 * frameskip for k in range(r)]
    assert ep["actions"].shape == (r * 5 * frameskip, 2) and ep["states"].shape == (len(ep["actions"]) + 1, 7)
    obs, states = replay(ep)                                      # the simulator is deterministic...
    assert np.array_equal(states, ep["states"])                   # ...so the saved actions rebuild the episode exactly
    assert obs["visual"].shape == (len(states), 224, 224, 3)
    _, goal_states = replay(ep, goal=True)                        # the goal segment ends at the goal state
    assert np.allclose(goal_states[-1], ep["goal_state"])
    # Planned actions in env units match what was executed for the first replan's chunk.
    assert np.allclose(ep["plans_env"][0, : 5 * frameskip], ep["actions"][: 5 * frameskip], atol=1e-5)


def test_train_from_cache(fake_pusht, tmp_path, monkeypatch):
    """Training reads cached tokens and runs with no encoder at all (model.load_encoder=false)."""
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))  # make the cache first
    monkeypatch.chdir(tmp_path)                   # the run folder (config, metrics, checkpoint) is written into tmp_path
    cfg = compose_cfg("train", ["experiment=dino_wm_pusht", f"data.root={fake_pusht}", "data.use_cache=true",
                                f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.steps=2",
                                "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                "train.device=cpu", *TINY_MODEL])
    assert np.isfinite(train(cfg)["val_z_loss"])  # trains without ever building an encoder


def test_kwm_patch_trains_from_cache_and_reloads_from_its_run_folder(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """experiment=kwm_patch_pusht trains a tiny K-WM-Patch from cached tokens, and load_run rebuilds it with its weights.

    The Hydra path for kwm_patch end to end: experiment preset -> model group and
    schema -> registry -> train_window -> loss -> configure_optimizers -> run
    folder -> load_run (both without and with ``model.load_encoder=true``).
    """
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    from kwm.runs import load_run
    from kwm.train import train

    # Inherited PatchLossConfig schema rejects unknown model.loss.* keys at Hydra compose time.
    for bad in ("model.loss.taw=0.02", "model.loss.l_rec_proprio=1.0", "model.proprio_readout.dpeth=1"):
        with pytest.raises((HydraException, OmegaConfBaseException)):
            compose_cfg("train", ["experiment=kwm_patch_pusht", bad])

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))  # tokens of width 8, like TINY_KWM_PATCH
    monkeypatch.chdir(tmp_path)                                    # the run folder is written into tmp_path
    cfg = compose_cfg("train", ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "data.use_cache=true",
                                f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.steps=2",
                                "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                "train.log_every=1", "train.device=cpu", *TINY_KWM_PATCH])
    assert cfg.name == "kwm_patch_pusht" and cfg.model.name == "kwm_patch"  # the preset swapped the model group

    out = train(cfg)                                               # 2 optimizer steps, then validation and a checkpoint
    terms = ["L_rec_viz", "L_pred_viz", "L_init_rec_viz", "L_prop", "L_dyn", "L_rep", "L_var", "L_roll_match", "L_roll_rec_viz", "L_roll_prop"]
    for k in terms + ["d_dyn", "d_rep", "delta_K_norm"]:            # every loss part is logged, for train and val
        assert np.isfinite(out[k]) and np.isfinite(out[f"val_{k}"]), k
    assert out["L_rec_viz"] > 0 and out["L_pred_viz"] == 0.0 and out["L_init_rec_viz"] == 0.0
    assert out["delta_K_norm"] > 0                                 # C's zero-initialized head has moved after the first step

    saved = torch.load(tmp_path / "checkpoints" / "last.pt", weights_only=True)  # the run checkpoint: trainable weights only
    _, model = load_run(tmp_path)                                  # rebuilt from the saved config; a missing or extra key would raise
    assert model.cfg.loss.window_len == 5 and model.encoder is None  # the saved config carries model.loss and load_encoder
    for k , v in model.trainable_state_dict().items():
        assert torch.equal(v , saved["model"][k]) , k               # every weight came back from the checkpoint

    # Simulator eval overrides model.load_encoder=true on top of a cache-trained run.
    _, with_enc = load_run(tmp_path, overrides=["model.load_encoder=true"])
    assert with_enc.encoder is not None
    img_obs = {"visual": torch.rand(1, 1, 3, 224, 224) * 2 - 1, "proprio": torch.randn(1, 1, 4)}
    belief = with_enc.init_belief(img_obs)
    assert belief.K.shape == (1, with_enc.cfg.n_K, with_enc.cfg.d_K)


def test_eval_from_released_style_config(fake_pusht, fake_dino, tmp_path):
    """experiment=dino_wm_pusht with no run folder: the model comes from the config (and model.checkpoint)."""
    from kwm.eval import evaluate

    cfg = compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan", f"data.root={fake_pusht}", "suite.n_goals=2",
                               "suite.modes=[open_loop]", "suite.sim_early_stop=true", "suite.visualize=false",
                               f"results_dir={tmp_path}", "device=cpu", *TINY_MODEL, *TINY_CEM])
    res = evaluate(cfg)                             # model from the config, no run folder
    assert "open_loop" in res and "mpc" not in res  # only the requested mode ran
    folder = Path(res["episodes_dir"])
    assert len(list(folder.glob("*.npz"))) == 2     # episodes are always saved...
    assert not list(folder.glob("*.mp4")) and not list(folder.glob("*.png"))  # ...videos and images only if visualize


def test_viz_suite_writes_video_for_one_goal(fake_pusht, fake_dino, tmp_path):
    """suite=viz plans one goal in both modes and writes a readable mp4 and a PNG for each."""
    import av
    import cv2

    from kwm.eval import evaluate
    from kwm.suites.common import setup_goals

    cfg = compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=viz", f"data.root={fake_pusht}", "suite.goal_index=1",
                               "suite.modes=[open_loop,mpc]", "suite.max_replans=2", "suite.hold_seconds=0.5",
                               f"results_dir={tmp_path}", "device=cpu", *TINY_MODEL, *TINY_CEM])
    assert cfg.suite.name == "viz" and cfg.suite.env.goal_horizon == 5  # plan.yaml's settings are inherited
    res = evaluate(cfg)
    assert res["goal_index"] == 1
    for mode in ("open_loop", "mpc"):
        r = res[mode]
        with av.open(r["video"]) as f:                     # the video decodes, at the expected size and length
            frames = list(f.decode(video=0))
        assert (frames[0].width, frames[0].height) == (2 * 2 * 224, 2 * 224 + 40)  # two panels, scale 2, header
        assert len(frames) == r["env_steps"] + 1 + 5       # start + every env step + 0.5 s held at 10 fps
        assert cv2.imread(r["image"]).shape == (2 * 224 + 40, 3 * 2 * 224, 3)    # start | final | goal
        assert Path(r["video"]).parent == Path(res["episodes_dir"])   # everything in the run's folder
        check_saved_episode(Path(r["episode"]), {"success": [None, r["success"]], "state_dist": [None, r["state_dist"]]},
                            1, frameskip=5)
    assert res["open_loop"]["env_steps"] == 25             # one 5-chunk plan of 5 env steps each
    assert res["mpc"]["env_steps"] == 25 * res["mpc"]["replans"]

    # goal_index=1 is goal 1 of the plan suite's set: same start state as sampling all of them.
    model_cfg = OmegaConf.create({"frameskip": 5})
    one = setup_goals(cfg, type("M", (), {"cfg": model_cfg})(), torch.device("cpu"), n=2, keep=[1])
    both = setup_goals(cfg, type("M", (), {"cfg": model_cfg})(), torch.device("cpu"), n=3)
    assert np.allclose(one.init_states[0], both.init_states[1]) and one.seeds[0] == both.seeds[1]


def test_configs_compose_with_dino_wm_defaults():
    """experiment=dino_wm_pusht yields DINO-WM's planner, model, suite and perf defaults; schemas reject bad types."""
    cfg = compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan"])            # no overrides: the real defaults
    assert OmegaConf.to_container(cfg.planner) == {"name": "dino_wm_cem", "horizon": 5, "num_samples": 300, "topk": 30,
                                                   "opt_steps": 30, "var_scale": 1.0, "alpha": 1.0}
    assert OmegaConf.to_container(cfg.perf) == {"precision": "auto", "attention": "auto", "compile": "auto",
                                                "compile_mode": "default", "rollout_batch_size": 150,
                                                "batch_goals": True, "kv_cache": True}
    assert cfg.model.n_patches == 196 and cfg.model.proprio_dim == 4 and cfg.model.frameskip == 5
    assert cfg.model.depth == 6
    assert cfg.suite.n_goals == 50 and cfg.suite.seed == 99 and cfg.suite.env.goal_horizon == 5
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    with pytest.raises((HydraException, OmegaConfBaseException)):                     # a non-integer batch size must be rejected
        compose_cfg("train", ["experiment=dino_wm_pusht", "train.batch_size=lots"])  # typed by the schema
    # Train perf has fused_optimizer and no eval-only keys; eval perf is the reverse.
    for eval_only in ("perf.rollout_batch_size=100", "perf.kv_cache=false"):
        with pytest.raises((HydraException, OmegaConfBaseException)):
            compose_cfg("train", [eval_only])
    with pytest.raises((HydraException, OmegaConfBaseException)):
        compose_cfg("eval", ["perf.fused_optimizer=on"])


@pytest.mark.parametrize("override", [
    "model.dpeth=4", "model.depth=deep", "planner.top_k=5", "planner.opt_steps=many",
    "data.use_cahce=true", "data.n_episode=10", "suite.n_goal=5", "suite.max_replan=2", "suite.env.success_pos=20",
    "perf.precison=bf16", "perf.rollout_batch_size=lots",
])
def test_config_groups_are_checked_against_their_dataclasses(override):
    """Every config group has a dataclass schema: a misspelled key or a wrong type fails when composing."""
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    with pytest.raises((HydraException, OmegaConfBaseException)):
        compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan", override])


def test_viz_schema_rejects_typos_and_has_no_unused_n_goals():
    """suite=viz uses VizSuiteConfig: typos fail and plan's unused n_goals is absent."""
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    cfg = compose_cfg("eval", ["suite=viz"])
    assert "n_goals" not in cfg.suite
    with pytest.raises((HydraException, OmegaConfBaseException)):
        compose_cfg("eval", ["suite=viz", "suite.goal_idx=1"])


def test_defaults_run_dino_wm_without_naming_an_experiment():
    """Plain `python -m kwm.train` / `kwm.eval` compose DINO-WM on Push-T with the plan suite."""
    t = compose_cfg("train", [])
    assert (t.name, t.model.name, t.data.name, t.train.batch_size) == ("dino_wm_pusht", "dino_wm", "pusht", 32)
    e = compose_cfg("eval", [])
    assert (e.model.name, e.planner.name, e.suite.name) == ("dino_wm", "dino_wm_cem", "plan")


@pytest.mark.parametrize("group", ["model", "suite"])
def test_every_model_and_suite_config_names_a_module_the_registry_finds(group):
    """configs/<group>/<x>.yaml's name is a module under kwm/<group>s/ with build() (models) or run() (suites)."""
    from kwm.registry import _load

    attr = {"model": "build", "suite": "run"}[group]          # what kwm/registry.py calls for each group
    stems = sorted(p.stem for p in (ROOT / "configs" / group).glob("*.yaml"))
    assert stems                                              # the glob found the configs
    for stem in stems:
        name = compose_cfg("eval", [f"{group}={stem}"])[group].name
        assert callable(_load(f"kwm.{group}s", name, attr)), f"configs/{group}/{stem}.yaml"


def test_registry_errors_name_the_problem(tmp_path, monkeypatch):
    """Unknown names, dotted names and modules without the function raise KeyError; a module's own broken import is raised as it is."""
    from kwm.registry import _load, build_model, get_suite

    with pytest.raises(KeyError, match="no kwm.models.nope"):
        build_model({"name": "nope"})
    with pytest.raises(KeyError, match="not a valid component name"):
        build_model({"name": "dino_wm.model"})                # would otherwise reach kwm.models.dino_wm.model
    with pytest.raises(KeyError, match=r"kwm.models.kwm_core has no build\(\)"):
        build_model({"name": "kwm_core"})                     # the shared filter library is not a runnable model
    with pytest.raises(KeyError, match=r"kwm.suites.common has no run\(\)"):
        get_suite("common")                                   # the shared helpers are not a suite
    # A module that exists but imports something missing: that error, not "no such component".
    (tmp_path / "fakepkg").mkdir()
    (tmp_path / "fakepkg" / "__init__.py").write_text("")
    (tmp_path / "fakepkg" / "broken.py").write_text("import kwm_no_such_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="kwm_no_such_dependency"):
        _load("fakepkg", "broken", "run")


def test_run_overrides_follow_the_run_model():
    """With run=, model.* and data.* overrides are kept for load_run; perf.* stays with Hydra; swapping a group fails."""
    from kwm.eval import run_overrides

    cli = ["run=runs/x", "model.dropout=0.0", "+data.root=/mnt/pusht", "suite=viz",
           "perf.precision=fp32", "planner.opt_steps=4", "dataset=ignored", "models_dir=ignored"]
    assert run_overrides("runs/x", cli) == ["model.dropout=0.0", "data.root=/mnt/pusht"]
    assert run_overrides(None, cli) == []                     # without a run, Hydra already applied them
    for bad in ("model=dino_wm", "data=pusht_dinowm", "~model.checkpoint"):
        with pytest.raises(ValueError, match="come from the run"):
            run_overrides("runs/x", [bad])


def test_make_env_rejects_keys_it_would_ignore():
    """A suite.env key that PushTEnv does not take is an error, not silently dropped."""
    env = {"name": "pusht", "render_size": 224, "with_velocity": True, "with_target": True, "goal_horizon": 5}
    assert make_env(env, 2).n == 2
    with pytest.raises(ValueError, match="success_pos"):
        make_env({**env, "success_pos": 20.0}, 1)


def test_val_batches_null_and_perf_resolution(fake_pusht, tmp_path, monkeypatch):
    """train.val_batches=null is accepted, perf resolves cleanly on CPU, and TF32 resets on fp32."""
    import os

    from kwm.models.dino_wm import DinoWM
    from kwm.perf import apply_perf, configure_precision, resolve_perf
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    monkeypatch.chdir(tmp_path)
    cfg = compose_cfg("train", [f"data.root={fake_pusht}", "data.use_cache=true", f"data.cache={tmp_path / 'cache'}",
                                "model.load_encoder=false", "train.steps=1", "train.batch_size=2",
                                "train.num_workers=0", "train.val_batches=null", "train.device=cpu",
                                "perf.precision=tf32", "perf.fused_optimizer=on", *TINY_MODEL])
    assert cfg.train.val_batches is None
    assert np.isfinite(train(cfg)["val_z_loss"])
    assert torch.get_float32_matmul_precision() == "high"
    resolved, amp = configure_precision("fp32", torch.device("cpu"))
    assert resolved == "fp32" and not amp["enabled"]
    assert torch.get_float32_matmul_precision() == "highest"

    # Auto on CPU picks fp32 + sdpa + uncompiled + unfused AdamW; fused_optimizer=on propagates to AdamW.
    cpu = torch.device("cpu")
    p_auto = resolve_perf(compose_cfg("train", []).perf, cpu)
    assert (p_auto.precision, p_auto.attention, p_auto.compile, p_auto.fused_optimizer) == ("fp32", "sdpa", False, False)
    p_on = resolve_perf(compose_cfg("train", ["perf.fused_optimizer=on"]).perf, cpu)
    m = DinoWM.from_config({"name": "dino_wm", "load_encoder": False, "visual_dim": 8, "depth": 1, "heads": 2,
                            "dim_head": 4, "mlp_dim": 16})
    apply_perf(m, p_on)
    assert all(opt.defaults["fused"] is True for opt in m.configure_optimizers())

    # Compiling defaults TRITON_DEFAULT_FP_FUSION=1 without clobbering an explicit user setting.
    monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION", raising=False)
    resolve_perf(compose_cfg("eval", ["perf.compile=on"]).perf, cpu)
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "1"
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "0")
    resolve_perf(compose_cfg("eval", ["perf.compile=on"]).perf, cpu)
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "0"

    # Invalid perf enum values fail loudly.
    for bad in ("perf.precision=fp16", "perf.attention=flash", "perf.compile=yes", "perf.compile_mode=fast"):
        with pytest.raises(ValueError):
            resolve_perf(compose_cfg("train", [bad]).perf, cpu)
    with pytest.raises(ValueError, match="rollout_batch_size"):
        resolve_perf(compose_cfg("eval", ["perf.rollout_batch_size=0"]).perf, cpu)


def test_train_raises_when_fewer_windows_than_batch_size(fake_pusht, tmp_path, monkeypatch):
    """If drop_last=True would yield zero batches, train() raises instead of looping forever."""
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    monkeypatch.chdir(tmp_path)
    cfg = compose_cfg("train", [f"data.root={fake_pusht}", "data.use_cache=true", f"data.cache={tmp_path / 'cache'}",
                                "model.load_encoder=false", "train.steps=2", "train.batch_size=999",
                                "train.num_workers=0", "train.device=cpu", *TINY_MODEL])
    with pytest.raises(ValueError, match="fewer than train.batch_size"):
        train(cfg)


def test_train_resume_save_every_and_load_run_skips_base_checkpoint(fake_pusht, tmp_path, monkeypatch):
    """save_every writes weights-only epoch_N.pt, resume continues from last.pt, and load_run ignores stale model.checkpoint."""
    from kwm.runs import load_run
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    run1 = tmp_path / "run1"
    run1.mkdir()
    monkeypatch.chdir(run1)
    base = [f"data.root={fake_pusht}", "data.use_cache=true", f"data.cache={tmp_path / 'cache'}",
            "model.load_encoder=false", "train.batch_size=32", "train.num_workers=0",
            "train.val_batches=1", "train.device=cpu", *TINY_MODEL]
    train(compose_cfg("train", [*base, "train.epochs=1", "train.save_every=1"]))
    last1 = torch.load(run1 / "checkpoints" / "last.pt", weights_only=True)
    snap1 = torch.load(run1 / "checkpoints" / "epoch_1.pt", weights_only=True)
    assert last1["epoch"] == 1 and "optimizers" in last1
    assert snap1["epoch"] == 1 and "optimizers" not in snap1  # weights-only snapshot

    # Resume into a second epoch from last.pt.
    run2 = tmp_path / "run2"
    run2.mkdir()
    monkeypatch.chdir(run2)
    train(compose_cfg("train", [*base, "train.epochs=2", "train.save_every=0",
                                f"train.resume={run1 / 'checkpoints' / 'last.pt'}"]))
    last2 = torch.load(run2 / "checkpoints" / "last.pt", weights_only=True)
    assert last2["epoch"] == 2 and last2["step"] > last1["step"]
    assert not (run2 / "checkpoints" / "epoch_2.pt").exists()

    # Stale base model.checkpoint in config.yaml must not break load_run (checkpoints/last.pt owns the weights).
    saved_cfg = OmegaConf.load(run2 / "config.yaml")
    saved_cfg.model.checkpoint = str(tmp_path / "nonexistent_base_model.pth")
    (run2 / "config.yaml").write_text(OmegaConf.to_yaml(saved_cfg, resolve=True))
    _, rebuilt = load_run(run2)
    assert rebuilt.encoder is None


def test_plan_rejects_unknown_mode_and_viz_rejects_negative_goal(fake_pusht, fake_dino, tmp_path):
    """Unknown suite.modes and negative suite.goal_index fail loudly instead of silently skipping."""
    from kwm.eval import evaluate

    bad_mode = compose_cfg("eval", [f"data.root={fake_pusht}", "suite=plan", "suite.n_goals=1",
                                    "suite.modes=[openloop]", f"results_dir={tmp_path}", "device=cpu",
                                    *TINY_MODEL, *TINY_CEM])
    with pytest.raises(ValueError, match="unknown planning mode"):
        evaluate(bad_mode)

    bad_goal = compose_cfg("eval", [f"data.root={fake_pusht}", "suite=viz", "suite.goal_index=-1",
                                    f"results_dir={tmp_path}", "device=cpu", *TINY_MODEL, *TINY_CEM])
    with pytest.raises(ValueError, match="goal_index"):
        evaluate(bad_goal)


def test_model_obs_without_velocity():
    """model_obs slices PUSHT_STATS to match 2-dim proprio when with_velocity is off."""
    from kwm.suites.common import model_obs

    env_obs = {"visual": np.zeros((2, 224, 224, 3), dtype=np.uint8), "proprio": np.zeros((2, 2), dtype=np.float32)}
    out = model_obs(env_obs, torch.device("cpu"))
    assert out["proprio"].shape == (2, 1, 2)


def test_cli_train_and_eval_entrypoints(fake_pusht, tmp_path):
    """Subprocess check of Hydra CLI handling on python -m kwm.train and kwm.eval."""
    import subprocess
    import sys

    cache_dir = tmp_path / "cache"
    build_cache(fake_pusht, cache_dir, DinoV2Encoder(backbone=FakeDino()))
    run_dir = tmp_path / "cli_run"
    cmd = [sys.executable, "-m", "kwm.train", f"hydra.run.dir={run_dir}", f"data.root={fake_pusht}",
           "data.use_cache=true", f"data.cache={cache_dir}", "model.load_encoder=false",
           "train.steps=1", "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
           "train.device=cpu", *TINY_MODEL]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert (run_dir / "checkpoints" / "last.pt").exists()

    # kwm.eval CLI must reject a misspelled config key at startup via Hydra.
    bad_eval = subprocess.run([sys.executable, "-m", "kwm.eval", f"results_dir={tmp_path}", "suite.n_goal=1"],
                              cwd=ROOT, capture_output=True, text=True, check=False)
    assert bad_eval.returncode != 0


def test_kwm_patch_eval_plan_and_viz_suites_with_belief_cem(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """Train a tiny KWMPatch from cache, then run both suite=plan and suite=viz with planner=belief_cem."""
    import av
    import cv2

    from kwm.eval import evaluate
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    run_dir = tmp_path / "kwm_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    tcfg = compose_cfg("train", ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "data.use_cache=true",
                                 f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.steps=2",
                                 "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                 "train.device=cpu", *TINY_KWM_PATCH])
    train(tcfg)

    # Plan suite (both open_loop and mpc), overriding model.load_encoder=true and n_plan_patches=16 on top of the run.
    plan_cfg = compose_cfg("eval", [f"run={run_dir}", "suite=plan", "planner=belief_cem", "suite.n_goals=2",
                                    "suite.max_replans=2", f"results_dir={tmp_path / 'plan_res'}", "device=cpu", *TINY_CEM])
    plan_res = evaluate(plan_cfg, overrides=["model.load_encoder=true", "model.decoder.n_plan_patches=16"])
    assert plan_res["planner"]["name"] == "belief_cem"
    for mode in ("open_loop", "mpc"):
        assert 0.0 <= plan_res[mode]["success_rate"] <= 1.0
        assert len(plan_res[mode]["success"]) == 2
    assert 1 <= plan_res["mpc"]["replans"] <= 2
    folder = Path(plan_res["episodes_dir"])
    assert sorted(p.name for p in folder.glob("*.npz")) == [f"goal{i:02d}_{m}.npz" for i in (0, 1) for m in ("mpc", "open_loop")]
    check_saved_episode(folder / "goal00_open_loop.npz", plan_res["open_loop"], 0, frameskip=5)
    check_saved_episode(folder / "goal01_mpc.npz", plan_res["mpc"], 1, frameskip=5)

    # Viz suite (single goal, both modes, vision-only alpha=0.0, receding-horizon chunks_per_replan=2).
    viz_cfg = compose_cfg("eval", [f"run={run_dir}", "suite=viz", "planner=belief_cem", "planner.alpha=0.0",
                                   "suite.goal_index=1", "suite.modes=[open_loop,mpc]", "suite.max_replans=2",
                                   "suite.chunks_per_replan=2", "suite.hold_seconds=0.5",
                                   f"results_dir={tmp_path / 'viz_res'}", "device=cpu", *TINY_CEM])
    viz_res = evaluate(viz_cfg, overrides=["model.load_encoder=true"])
    assert viz_res["goal_index"] == 1
    assert viz_res["open_loop"]["env_steps"] == 25                    # 5 chunks x 5 env steps
    assert viz_res["mpc"]["env_steps"] == 10 * viz_res["mpc"]["replans"]  # 2 chunks x 5 env steps per replan
    for mode in ("open_loop", "mpc"):
        r = viz_res[mode]
        with av.open(r["video"]) as f:
            frames = list(f.decode(video=0))
        assert (frames[0].width, frames[0].height) == (2 * 2 * 224, 2 * 224 + 40)
        assert len(frames) == r["env_steps"] + 1 + 5                  # start + executed steps + 0.5 s hold at 10 fps
        assert cv2.imread(r["image"]).shape == (2 * 224 + 40, 3 * 2 * 224, 3)


def test_dino_wm_and_errors_with_belief_cem(fake_pusht, fake_dino, tmp_path):
    """DinoWM runs through planner=belief_cem; schema validates belief_cem; mismatched planner/model fails loudly."""
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    from kwm.eval import evaluate

    # Default belief_cem schema matches DINO-WM's Push-T search budget and rejects typos.
    bcfg = compose_cfg("eval", ["planner=belief_cem"])
    assert OmegaConf.to_container(bcfg.planner) == {"name": "belief_cem", "horizon": 5, "num_samples": 300,
                                                    "topk": 30, "opt_steps": 30, "var_scale": 1.0, "alpha": 1.0}
    with pytest.raises((HydraException, OmegaConfBaseException)):
        compose_cfg("eval", ["planner=belief_cem", "planner.top_k=5"])

    # DinoWM runs end to end through planner=belief_cem in both plan modes.
    ecfg = compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan", "planner=belief_cem",
                                f"data.root={fake_pusht}", "suite.n_goals=1", "suite.max_replans=2",
                                "suite.visualize=false", f"results_dir={tmp_path / 'dino_belief'}",
                                "device=cpu", *TINY_MODEL, *TINY_CEM])
    res = evaluate(ecfg)
    assert res["planner"]["name"] == "belief_cem"
    assert "open_loop" in res and "mpc" in res

    # Pairing kwm_patch with dino_wm_cem fails loudly before goal setup with a CLI hint.
    mismatch = compose_cfg("eval", ["experiment=kwm_patch_pusht", "suite=plan", "planner=dino_wm_cem",
                                    f"data.root={fake_pusht}", "suite.n_goals=1",
                                    f"results_dir={tmp_path / 'mismatch'}", "device=cpu", *TINY_KWM_PATCH, *TINY_CEM])
    with pytest.raises(ValueError, match="pass planner=belief_cem"):
        evaluate(mismatch)


def test_belief_eval_is_reproducible_across_viz_plan_and_mode_subsets(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """Goal i in suite=viz matches goal i in suite=plan identically, and modes=[mpc] matches modes=[open_loop,mpc]."""
    from kwm.eval import evaluate
    from kwm.suites.episodes import load_episode
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    run_dir = tmp_path / "kwm_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    tcfg = compose_cfg("train", ["experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "data.use_cache=true",
                                 f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.steps=2",
                                 "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
                                 "train.device=cpu", *TINY_KWM_PATCH])
    train(tcfg)

    # P's output layer starts at zero and two steps barely move it, so actions would hardly change K and all
    # candidate costs would tie to about 1e-6. Rounding, which depends on the batch size (3 goals in plan, 1 in
    # viz), would then pick the elites. Random output weights in the saved run make the costs clearly different.
    last = run_dir / "checkpoints" / "last.pt"
    payload = torch.load(last, weights_only=True)
    key = "predictor.out_proj.weight"
    payload["model"][key] = 0.2 * torch.randn(payload["model"][key].shape, generator=torch.Generator().manual_seed(0))
    torch.save(payload, last)

    costs = []                                                   # every (n,) cost tensor CEM ranks, from all three runs
    goal_cost = KWMPatch.goal_cost

    def _recording_goal_cost(self, *args, **kwargs):
        """The real goal_cost, keeping a copy of what it returns."""
        costs.append(goal_cost(self, *args, **kwargs))
        return costs[-1]

    monkeypatch.setattr(KWMPatch, "goal_cost", _recording_goal_cost)

    shared = [f"run={run_dir}", "planner=belief_cem", "suite.seed=17", "suite.max_replans=2", "device=cpu", *TINY_CEM]
    ovr = ["model.load_encoder=true", "model.decoder.n_plan_patches=16"]

    # 1. Plan suite with 3 goals (0, 1, 2) in both modes.
    plan_res = evaluate(compose_cfg("eval", [*shared, "suite=plan", "suite.n_goals=3", "suite.visualize=false",
                                             f"results_dir={tmp_path / 'plan'}"]), overrides=ovr)
    # 2. Viz suite on goal 2 in both modes.
    viz_both = evaluate(compose_cfg("eval", [*shared, "suite=viz", "suite.goal_index=2", "suite.modes=[open_loop,mpc]",
                                             f"results_dir={tmp_path / 'viz_both'}"]), overrides=ovr)
    # 3. Viz suite on goal 2 in mpc-only mode (no open_loop run before it).
    viz_mpc = evaluate(compose_cfg("eval", [*shared, "suite=viz", "suite.goal_index=2", "suite.modes=[mpc]",
                                            f"results_dir={tmp_path / 'viz_mpc'}"]), overrides=ovr)

    # Precondition: the last elite and the first non-elite (2 of 6 kept, TINY_CEM) are far apart next to float32 rounding.
    ranked = torch.cat([c.reshape(-1, 6) for c in costs]).sort(dim=1).values
    assert (ranked[:, 2] - ranked[:, 1]).min().item() > 1e-5, "CEM costs are nearly tied, so rounding picks the elites"

    for mode in ("open_loop", "mpc"):
        ep_plan = load_episode(Path(plan_res["episodes_dir"]) / f"goal02_{mode}.npz")
        ep_viz = load_episode(viz_both[mode]["episode"])
        assert np.allclose(ep_plan["plans"], ep_viz["plans"], atol=1e-5)
        assert np.allclose(ep_plan["actions"], ep_viz["actions"], atol=1e-5)
        assert np.allclose(ep_plan["states"], ep_viz["states"], atol=1e-5)
        assert np.isclose(ep_plan["state_dist"], ep_viz["state_dist"], atol=1e-5)

    # mpc alone produces identical plans and states to mpc run after open_loop.
    ep_mpc_only = load_episode(viz_mpc["mpc"]["episode"])
    ep_mpc_after = load_episode(viz_both["mpc"]["episode"])
    assert np.allclose(ep_mpc_only["plans"], ep_mpc_after["plans"], atol=1e-5)
    assert np.array_equal(ep_mpc_only["states"], ep_mpc_after["states"])


def test_training_is_reproducible_and_validation_is_rng_isolated(fake_pusht, tmp_path, monkeypatch):
    """Same seed yields identical KWMPatch weights and val metrics, and changing val_batches does not alter training."""
    from kwm.train import derive_seed, evaluate as val_evaluate, fixed_val_subset, train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    common = ["experiment=kwm_patch_pusht", "seed=42", f"data.root={fake_pusht}", "data.use_cache=true",
              f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.epochs=2",
              "train.batch_size=4", "train.num_workers=0", "train.save_every=0", "train.device=cpu", *TINY_KWM_PATCH]

    run1 = tmp_path / "run1"
    run1.mkdir()
    monkeypatch.chdir(run1)
    out1 = train(compose_cfg("train", [*common, "train.val_batches=1"]))

    run2 = tmp_path / "run2"
    run2.mkdir()
    monkeypatch.chdir(run2)
    out2 = train(compose_cfg("train", [*common, "train.val_batches=2"]))

    # Validation fork_rng keeps epoch 2 training identical even though run1 and run2 ran different val_batches.
    w1 = torch.load(run1 / "checkpoints" / "last.pt", weights_only=True)["model"]
    w2 = torch.load(run2 / "checkpoints" / "last.pt", weights_only=True)["model"]
    for k in w1:
        assert torch.equal(w1[k], w2[k]), f"weight diverged on {k}"

    # Repeated validation with the same seed on the exact same model is bit-for-bit identical.
    from kwm.data.datasets import build_datasets
    from kwm.runs import load_run
    from torch.utils.data import DataLoader

    cfg1, model = load_run(run1)
    ds = build_datasets(OmegaConf.to_container(cfg1.data, resolve=True), *model.train_window())["val"]
    loader = DataLoader(fixed_val_subset(ds, 42, 1, 4), batch_size=4, shuffle=False)  # the windows train() scored
    v_seed = derive_seed(42, "val")
    v1 = val_evaluate(model, loader, torch.device("cpu"), {"device_type": "cpu", "enabled": False}, 1, seed=v_seed)
    v2 = val_evaluate(model, loader, torch.device("cpu"), {"device_type": "cpu", "enabled": False}, 1, seed=v_seed)
    assert v1 == v2 and out1["val_L_rec_viz"] == pytest.approx(v1["val_L_rec_viz"], abs=1e-6)
    assert out1["val_L_rec_viz"] > 0 and out1["val_L_pred_viz"] == 0.0 and out1["val_L_init_rec_viz"] == 0.0
    assert np.isfinite(out2["val_L_rec_viz"]) and np.isfinite(out2["val_L_pred_viz"]) and np.isfinite(out2["val_L_init_rec_viz"])


def test_lr_multiplier_warmup_cosine_and_validation():
    """lr_multiplier ramps linearly during warmup, stays 1.0 for constant, decays smoothly for cosine, and rejects bad inputs."""
    from kwm.train import lr_multiplier

    # Constant with no warmup: exact DINO-WM parity (always 1.0).
    assert [lr_multiplier(s, total_steps=10, warmup_steps=0, schedule="constant") for s in (1, 5, 10)] == [1.0, 1.0, 1.0]
    # Linear warmup then constant.
    assert lr_multiplier(1, total_steps=10, warmup_steps=4, schedule="constant") == pytest.approx(0.25)
    assert lr_multiplier(4, total_steps=10, warmup_steps=4, schedule="constant") == pytest.approx(1.0)
    assert lr_multiplier(10, total_steps=10, warmup_steps=4, schedule="constant") == pytest.approx(1.0)
    # Cosine decay: 1-step run stays at 1.0; multi-step run starts at 1.0 post-warmup and decays smoothly toward 0.
    assert lr_multiplier(1, total_steps=1, warmup_steps=0, schedule="cosine") == pytest.approx(1.0)
    assert lr_multiplier(5, total_steps=14, warmup_steps=4, schedule="cosine") == pytest.approx(1.0)
    assert lr_multiplier(10, total_steps=14, warmup_steps=4, schedule="cosine") == pytest.approx(0.5)
    assert 0.0 < lr_multiplier(14, total_steps=14, warmup_steps=4, schedule="cosine") < 0.05

    with pytest.raises(ValueError, match="step"):
        lr_multiplier(0, total_steps=10)
    with pytest.raises(ValueError, match="lr_schedule"):
        lr_multiplier(1, total_steps=10, schedule="linear")


def test_kwm_patch_schedule_and_grad_clip_survive_resume_and_eval_composes(fake_pusht, tmp_path, monkeypatch):
    """Warmup + cosine LR continues from saved step on resume without clobbering peak LR, and eval composes kwm_patch_pusht."""
    from kwm.train import lr_multiplier, train

    # Eval must still compose experiment=kwm_patch_pusht cleanly (optimization settings live on cfg.model, not cfg.train).
    eval_cfg = compose_cfg("eval", ["experiment=kwm_patch_pusht", "planner=belief_cem"])
    assert eval_cfg.model.name == "kwm_patch" and eval_cfg.model.grad_clip == 1.0 and eval_cfg.model.lr_schedule == "cosine"

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    shared = [
        "experiment=kwm_patch_pusht", "seed=0", f"data.root={fake_pusht}", "data.use_cache=true",
        f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false",
        "model.lr=1e-3", "model.warmup_steps=2", "model.lr_schedule=cosine", "model.grad_clip=0.5",
        "train.batch_size=2", "train.num_workers=0", "train.val_batches=1", "train.save_every=0",
        "train.device=cpu", *TINY_KWM_PATCH,
    ]
    # Run 1 stops after step 3 (post-warmup cosine); run 2 resumes to step 6 and must match the exact step-6 LR.
    run1, run2 = tmp_path / "run1", tmp_path / "run2"
    run1.mkdir(); run2.mkdir()
    monkeypatch.chdir(run1)
    train(compose_cfg("train", [*shared, "train.steps=3"]))
    ckpt1 = torch.load(run1 / "checkpoints" / "last.pt", weights_only=True)
    assert ckpt1["step"] == 3
    lr_step3 = ckpt1["optimizers"][0]["param_groups"][0]["lr"]
    assert lr_step3 == pytest.approx(1e-3 * lr_multiplier(3, total_steps=3, warmup_steps=2, schedule="cosine"))

    monkeypatch.chdir(run2)
    train(compose_cfg("train", [*shared, "train.steps=6", f"train.resume={run1 / 'checkpoints' / 'last.pt'}"]))
    ckpt2 = torch.load(run2 / "checkpoints" / "last.pt", weights_only=True)
    assert ckpt2["step"] == 6
    lr_step6 = ckpt2["optimizers"][0]["param_groups"][0]["lr"]
    assert lr_step6 == pytest.approx(1e-3 * lr_multiplier(6, total_steps=6, warmup_steps=2, schedule="cosine"))
    assert lr_step6 < lr_step3                                     # cosine decay kept decreasing from peak LR, not from resumed LR


def test_register_schemas_is_torch_free():
    """register_schemas() must not import torch (AGENTS.md invariant for fast Hydra startup)."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "from kwm.config.schema import register_schemas; "
        "register_schemas(); "
        "assert 'torch' not in sys.modules, 'register_schemas() imported torch'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_mid_epoch_checkpoint_val_and_resume(fake_pusht, tmp_path, monkeypatch):
    """Mid-epoch save/val fire during long epochs, resume continues from step_in_epoch, and fused flag is preserved."""
    import json

    from kwm.config.schema import TrainSettings
    from kwm.runs import load_checkpoint, load_run, save_checkpoint
    from kwm.train import _EpochShuffleSampler, train

    # Sampler yields distinct permutations per epoch and slices cleanly from start_batch on mid-epoch resume.
    sampler = _EpochShuffleSampler(n=20, base_seed=7, batch_size=4)
    sampler.set_epoch(1, start_batch=0)
    ep1_full = list(sampler)
    sampler.set_epoch(1, start_batch=2)
    ep1_tail = list(sampler)
    assert ep1_tail == ep1_full[8:]                                # skips first 2 batches (8 samples) exactly
    sampler.set_epoch(2, start_batch=0)
    assert list(sampler) != ep1_full                               # epoch 2 gets a fresh seeded permutation

    # load_checkpoint preserves the current optimizer's fused flag rather than overwriting it from the saved device.
    p = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([p], lr=1e-3)
    opt.param_groups[0]["fused"] = True
    ckpt_path = save_checkpoint(tmp_path / "fused_run", torch.nn.Linear(2, 2), [opt],
                                epoch=1, step=3, step_in_epoch=3, epoch_done=False)
    opt2 = torch.optim.AdamW([p], lr=1e-3)
    opt2.param_groups[0]["fused"] = False
    state = load_checkpoint(ckpt_path, torch.nn.Linear(2, 2), [opt2])
    assert opt2.param_groups[0]["fused"] is False                  # kept current machine's fused setting
    assert state.epoch == 1 and state.step == 3 and state.step_in_epoch == 3 and state.epoch_done is False

    # Train a cached K-WM-Patch run with mid-epoch val (every 4), last.pt (every 3), and step snapshots (every 4), stopping at step 5 of 12.
    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    shared = [
        "experiment=kwm_patch_pusht", "seed=5", f"data.root={fake_pusht}", "data.use_cache=true",
        f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.epochs=2",
        "train.batch_size=4", "train.num_workers=0", "train.val_batches=1", "train.log_every=2",
        "train.save_every=1", "train.save_every_steps=3", "train.keep_every_steps=4", "train.val_every_steps=4",
        "train.tensorboard=false", "train.device=cpu", *TINY_KWM_PATCH,
    ]
    run1, run2 = tmp_path / "mid1", tmp_path / "mid2"
    run1.mkdir(); run2.mkdir()
    monkeypatch.chdir(run1)
    train(compose_cfg("train", [*shared, "train.steps=5"]))
    ckpt1 = torch.load(run1 / "checkpoints" / "last.pt", weights_only=True)
    assert ckpt1["epoch"] == 1 and ckpt1["step"] == 5 and ckpt1["step_in_epoch"] == 5 and ckpt1["epoch_done"] is False
    assert ckpt1["best_val_loss"] is not None and ckpt1["best_val_loss"] > 0
    assert not (run1 / "checkpoints" / "epoch_1.pt").exists()      # periodic epoch snapshot waits for epoch completion
    assert (run1 / "checkpoints" / "best.pt").exists()             # weights-only best validation checkpoint written
    assert (run1 / "checkpoints" / "step_4.pt").exists()           # periodic step snapshot at step 4 (keep_every_steps=4)
    best1 = torch.load(run1 / "checkpoints" / "best.pt", weights_only=True)
    assert "optimizers" not in best1 and best1["val_total_loss"] == pytest.approx(ckpt1["best_val_loss"])
    step4 = torch.load(run1 / "checkpoints" / "step_4.pt", weights_only=True)
    assert "optimizers" not in step4 and step4["step"] == 4
    recs1 = [json.loads(line) for line in (run1 / "metrics.jsonl").read_text().splitlines()]
    val_steps1 = [r["step"] for r in recs1 if "val_total_loss" in r]
    assert 4 in val_steps1 and 5 in val_steps1                     # mid-epoch val at step 4 + exit val at step 5

    # Both best.pt and step_4.pt reload cleanly through load_run.
    _, loaded_best = load_run(run1, checkpoint="best.pt")
    _, loaded_step = load_run(run1, checkpoint="step_4.pt")
    assert loaded_best is not None and loaded_step is not None

    # Resuming from mid-epoch last.pt finishes epoch 1 at step 12 (7 remaining batches, no duplicate epoch 1 start),
    # writes step_8.pt + step_12.pt + epoch_1.pt, and carries best_val_loss forward.
    monkeypatch.chdir(run2)
    train(compose_cfg("train", [*shared, "train.steps=12", f"train.resume={run1 / 'checkpoints' / 'last.pt'}"]))
    ckpt2 = torch.load(run2 / "checkpoints" / "last.pt", weights_only=True)
    assert ckpt2["epoch"] == 1 and ckpt2["step"] == 12 and ckpt2["epoch_done"] is True
    assert ckpt2["best_val_loss"] <= ckpt1["best_val_loss"]        # best_val_loss never regresses across resume
    assert (run2 / "checkpoints" / "epoch_1.pt").exists()          # written once epoch 1 actually completes
    assert (run2 / "checkpoints" / "step_8.pt").exists() and (run2 / "checkpoints" / "step_12.pt").exists()

    with pytest.raises(ValueError, match="keep_every_steps"):
        TrainSettings(keep_every_steps=-1)


def test_eval_run_auto_encoder_inherited_name_and_cli_model_overrides(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """kwm.eval auto-enables encoder for plan/viz, inherits run name, and validates model.* CLI overrides on run=."""
    import subprocess
    import sys

    from kwm.eval import evaluate
    from kwm.train import train

    build_cache(fake_pusht, tmp_path / "cache", DinoV2Encoder(backbone=FakeDino()))
    run_dir = tmp_path / "kwm_run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    train(compose_cfg("train", [
        "experiment=kwm_patch_pusht", f"data.root={fake_pusht}", "data.use_cache=true",
        f"data.cache={tmp_path / 'cache'}", "model.load_encoder=false", "train.steps=1",
        "train.batch_size=2", "train.num_workers=0", "train.val_batches=1",
        "train.tensorboard=false", "train.device=cpu", *TINY_KWM_PATCH,
    ]))

    # 1. suite=plan on a cache-trained run needs NO model.load_encoder=true and inherits name=kwm_patch_pusht.
    plan_dir = tmp_path / "plan_auto"
    plan_cfg = compose_cfg("eval", [
        f"run={run_dir}", "suite=plan", "planner=belief_cem", "suite.n_goals=1",
        "suite.modes=[open_loop]", "suite.visualize=false", f"results_dir={plan_dir}", "device=cpu", *TINY_CEM,
    ])
    plan_res = evaluate(plan_cfg)
    assert plan_res["planner"]["name"] == "belief_cem"
    jsons = list(plan_dir.glob("*/results.json"))
    assert len(jsons) == 1 and jsons[0].parent.name.startswith("kwm_patch_pusht_plan_")
    plan_saved = OmegaConf.load(jsons[0].with_name("config.yaml"))
    assert plan_saved.model.name == "kwm_patch" and plan_saved.model.load_encoder is True

    # Explicit name= override is respected.
    custom_dir = tmp_path / "plan_custom"
    custom_cfg = compose_cfg("eval", [
        f"run={run_dir}", "suite=plan", "planner=belief_cem", "name=custom_label", "suite.n_goals=1",
        "suite.modes=[open_loop]", "suite.visualize=false", f"results_dir={custom_dir}", "device=cpu", *TINY_CEM,
    ])
    evaluate(custom_cfg, name_overridden=True)
    assert any(p.parent.name.startswith("custom_label_plan_") for p in custom_dir.glob("*/results.json"))

    # 2. suite=diagnostics keeps load_encoder=false on the cached run and inherits the run name.
    diag_dir = tmp_path / "diag_auto"
    diag_cfg = compose_cfg("eval", [
        f"run={run_dir}", "suite=diagnostics", "suite.n_episodes=1", "suite.max_steps=4",
        "suite.open_loop_horizon=2", "suite.probe_episodes=0", "suite.visualize=false",
        f"results_dir={diag_dir}", "device=cpu",
    ])
    evaluate(diag_cfg)
    (diag_json,) = diag_dir.glob("*/results.json")
    assert diag_json.parent.name.startswith("kwm_patch_pusht_diagnostics_")
    assert OmegaConf.load(diag_json.with_name("config.yaml")).model.load_encoder is False

    # 3. Subprocess CLI accepts kwm_patch-specific model.* overrides with run= (no KeyError against DinoWMConfig).
    cli_dir = tmp_path / "cli_diag"
    ok = subprocess.run([
        sys.executable, "-m", "kwm.eval", f"run={run_dir}", "suite=diagnostics",
        "suite.n_episodes=1", "suite.max_steps=4", "suite.open_loop_horizon=2",
        "suite.probe_episodes=0", "suite.visualize=false",
        "model.decoder.n_plan_patches=16", f"results_dir={cli_dir}", "device=cpu",
    ], cwd=ROOT, capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr
    (cli_json,) = cli_dir.glob("*/results.json")
    assert OmegaConf.load(cli_json.with_name("config.yaml")).model.decoder.n_plan_patches == 16

    # Subprocess CLI still rejects typos under model.* and still rejects explicit model= group swaps with run=.
    typo = subprocess.run([
        sys.executable, "-m", "kwm.eval", f"run={run_dir}", "suite=diagnostics",
        "model.decoder.n_plan_patche=16", f"results_dir={cli_dir}", "device=cpu",
    ], cwd=ROOT, capture_output=True, text=True, check=False)
    assert typo.returncode != 0

    swap = subprocess.run([
        sys.executable, "-m", "kwm.eval", f"run={run_dir}", "model=dino_wm",
        "suite=diagnostics", f"results_dir={cli_dir}", "device=cpu",
    ], cwd=ROOT, capture_output=True, text=True, check=False)
    assert swap.returncode != 0 and "come from the run's config" in (swap.stderr + swap.stdout)


def test_early_validation_for_suites_data_and_train(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """Invalid data.n_episodes, train mid-epoch settings, suite MPC/modes settings, and missing encoder fail loudly."""
    from kwm.config.schema import PlanSuiteConfig, PushTDataConfig, TrainSettings, VizSuiteConfig
    from kwm.data.datasets import PushTTrajectories
    from kwm.eval import evaluate
    from kwm.planning.belief_cem import plan_belief_mpc
    from kwm.train import train

    monkeypatch.chdir(tmp_path)

    # Dataset and schema dataclasses reject n_episodes < 1 and negative mid-epoch intervals.
    with pytest.raises(ValueError, match="n_episodes"):
        PushTTrajectories(fake_pusht / "val", n_episodes=0)
    with pytest.raises(ValueError, match="n_episodes"):
        PushTDataConfig(n_episodes=0)
    with pytest.raises(ValueError, match="save_every_steps"):
        TrainSettings(save_every_steps=-1)
    with pytest.raises(ValueError, match="val_every_steps"):
        TrainSettings(val_every_steps=-1)
    for bad_train in ("train.save_every_steps=-1", "train.val_every_steps=-1"):
        with pytest.raises(ValueError):
            train(compose_cfg("train", [bad_train]))

    # Suite schema and runtime validation reject max_replans < 1 and chunks_per_replan < 1.
    with pytest.raises(ValueError, match="max_replans"):
        PlanSuiteConfig(max_replans=0)
    with pytest.raises(ValueError, match="chunks_per_replan"):
        VizSuiteConfig(chunks_per_replan=0)
    with pytest.raises(ValueError, match="max_replans"):
        plan_belief_mpc(None, None, None, None, max_replans=0)     # fails before touching model/env
    with pytest.raises(ValueError, match="max_replans"):
        evaluate(compose_cfg("eval", [
            "experiment=kwm_patch_pusht", "planner=belief_cem", "suite=plan", f"data.root={fake_pusht}",
            "suite.max_replans=0", f"results_dir={tmp_path / 'bad_replans'}", "device=cpu", *TINY_KWM_PATCH, *TINY_CEM,
        ]))
    with pytest.raises(ValueError, match="chunks_per_replan"):
        evaluate(compose_cfg("eval", [
            "experiment=kwm_patch_pusht", "planner=belief_cem", "suite=viz", f"data.root={fake_pusht}",
            "suite.chunks_per_replan=0", f"results_dir={tmp_path / 'bad_cpr'}", "device=cpu", *TINY_KWM_PATCH, *TINY_CEM,
        ]))

    # chunks_per_replan > planner.horizon fails loudly when mpc is enabled.
    bad_chunk = compose_cfg("eval", [
        "experiment=kwm_patch_pusht", "planner=belief_cem", "suite=plan", f"data.root={fake_pusht}",
        "suite.modes=[mpc]", "suite.chunks_per_replan=6", "planner.horizon=5",
        f"results_dir={tmp_path / 'bad_chunk'}", "device=cpu", *TINY_KWM_PATCH, *TINY_CEM,
    ])
    with pytest.raises(ValueError, match="chunks_per_replan"):
        evaluate(bad_chunk)

    # suite=viz validates suite.modes before loading goals, and both plan/viz fail cleanly if encoder is None.
    bad_viz_mode = compose_cfg("eval", [
        "experiment=kwm_patch_pusht", "planner=belief_cem", "suite=viz", f"data.root={fake_pusht}",
        "suite.modes=[bogus]", f"results_dir={tmp_path / 'bad_viz_mode'}", "device=cpu", *TINY_KWM_PATCH, *TINY_CEM,
    ])
    with pytest.raises(ValueError, match="unknown planning mode"):
        evaluate(bad_viz_mode)

    for suite_name in ("plan", "viz"):
        no_enc = compose_cfg("eval", [
            "experiment=kwm_patch_pusht", "planner=belief_cem", f"suite={suite_name}", f"data.root={fake_pusht}",
            "model.load_encoder=false", f"results_dir={tmp_path / f'no_enc_{suite_name}'}",
            "device=cpu", *TINY_KWM_PATCH, *TINY_CEM,
        ])
        with pytest.raises(ValueError, match="requires an image encoder"):
            evaluate(no_enc)


def test_state_error_and_action_summaries_match_hand_computation():
    """summarize_state_errors and summarize_actions match exact hand-computed norms, angle wrap, and overshoot."""
    from kwm.suites.common import summarize_actions, summarize_state_errors

    # Two goals: goal 0 finishes within < 20 px and < 20 deg (wrapped across 2*pi);
    # goal 1 passes right through the goal at step 1 then overshoots at step 2.
    init_states = np.array([
        [100.0, 100.0, 200.0, 200.0, 0.0, 0.0, 0.0],
        [100.0, 100.0, 200.0, 200.0, 1.0, 0.0, 0.0],
    ], dtype=np.float32)
    goal_states = np.array([
        [100.0, 100.0, 200.0, 200.0, 0.05, 0.0, 0.0],
        [110.0, 110.0, 210.0, 210.0, 1.5, 0.0, 0.0],
    ], dtype=np.float32)
    states = np.array([
        [
            init_states[0],
            [103.0, 104.0, 200.0, 200.0, 2 * np.pi - 0.05, 0.0, 0.0],   # step 1
            [103.0, 104.0, 200.0, 200.0, 2 * np.pi - 0.05, 0.0, 0.0],   # step 2 (final): pusher err 5, angle err 0.1 rad
        ],
        [
            init_states[1],
            goal_states[1].copy(),                                       # step 1: exact hit (best_state_dist == 0)
            [140.0, 150.0, 210.0, 210.0, 1.5 + np.pi / 2, 0.0, 0.0],    # step 2 (final): pusher err 50, angle err 90 deg
        ],
    ], dtype=np.float32)

    se = summarize_state_errors(init_states, goal_states, states, replan_end_indices=[1, 2])
    assert se["pos_success"] == [True, False] and se["angle_success"] == [True, False]
    assert se["final_success_rate"] == pytest.approx(0.5)
    assert se["pusher_pos_error_px"]["per_goal"] == pytest.approx([5.0, 50.0], abs=1e-5)
    assert se["block_pos_error_px"]["per_goal"] == pytest.approx([0.0, 0.0], abs=1e-5)
    assert se["pos_error_px"]["per_goal"] == pytest.approx([5.0, 50.0], abs=1e-5)
    assert se["block_angle_error_deg"]["per_goal"] == pytest.approx([np.degrees(0.1), 90.0], abs=1e-4)
    assert se["best_state_dist"]["per_goal"][1] == pytest.approx(0.0, abs=1e-6)
    assert se["best_state_dist"]["env_step_per_goal"][1] == 1            # detected overshoot from step 1 -> step 2
    assert se["by_replan"]["env_step"] == [1, 2]
    assert se["by_replan"]["mean_pos_error_px"] == pytest.approx([2.5, 27.5], abs=1e-5)

    acts = np.array([[[3.0, 4.0], [0.0, 0.0]]], dtype=np.float32)       # norms [5, 0] -> mean 2.5, max 5, abs_max 4
    astats = summarize_actions(acts)
    assert astats["l2_norm_mean"] == pytest.approx(2.5)
    assert astats["l2_norm_max"] == pytest.approx(5.0)
    assert astats["abs_max"] == pytest.approx(4.0)


def test_eval_results_include_metadata_timing_and_error_breakdowns(fake_pusht, fake_dino, tmp_path, monkeypatch):
    """suite=plan and suite=viz persist provenance, timing per plan/step, counts, CEM cost traces, and error breakdowns."""
    import json

    from kwm.eval import evaluate
    from kwm.train import train

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    train(compose_cfg("train", [
        f"data.root={fake_pusht}", "train.steps=2", "train.batch_size=2", "train.num_workers=0",
        "train.val_batches=1", "train.tensorboard=false", "train.device=cpu", *TINY_MODEL,
    ]))

    # 1. suite=plan (open_loop + mpc) with opt_steps=3 so steady-state timing excludes iter 1.
    plan_res = evaluate(compose_cfg("eval", [
        f"run={run_dir}", "checkpoint=best.pt", "suite=plan", "suite.n_goals=2",
        "suite.modes=[open_loop,mpc]", "suite.max_replans=2", "suite.visualize=false",
        "planner.opt_steps=3", "planner.num_samples=6", "planner.topk=2", "planner.horizon=5",
        f"results_dir={tmp_path / 'plan_results'}", "device=cpu",
    ]))
    (plan_json,) = (tmp_path / "plan_results").glob("*/results.json")
    loaded = json.loads(plan_json.read_text())

    # Top-level eval metadata.
    assert isinstance(loaded["timestamp"], str) and "T" in loaded["timestamp"]
    assert set(loaded["git"]) == {"commit", "branch", "dirty"}
    assert loaded["system"]["device"] == "cpu" and loaded["system"]["peak_gpu_memory_mb"] is None
    assert loaded["model"]["name"] == "dino_wm" and loaded["model"]["n_params"] > 0
    assert loaded["model"]["checkpoint_epoch"] == 1 and loaded["model"]["checkpoint_step"] == 2
    assert loaded["model"]["checkpoint_val_loss"] is not None
    assert loaded["eval_timing"]["total_seconds"] >= loaded["eval_timing"]["suite_seconds"] >= 0.0
    assert loaded["setup_seconds"] >= 0.0 and loaded["goal_indices"] == [0, 1] and len(loaded["goal_seeds"]) == 2

    # Per-mode counts, timing identities, CEM cost history, and decomposed state errors.
    for mode in ("open_loop", "mpc"):
        r = loaded[mode]
        c, t = r["counts"], r["timing"]
        n_rep = 1 if mode == "open_loop" else r["replans"]
        assert r["n_solved"] + r["n_failed"] == 2
        assert r["seconds"] == pytest.approx(t["total_seconds"])
        assert c["total_plans"] == 2 * n_rep
        assert c["total_cem_iters"] == 3 * n_rep
        assert c["imagined_rollouts"] == c["total_cem_iters"] * 2 * 6
        assert c["imagined_model_steps"] == c["imagined_rollouts"] * 5
        assert c["total_executed_model_steps"] == 2 * 5 * n_rep
        assert c["total_executed_env_steps"] == c["total_executed_model_steps"] * 5
        assert t["sec_per_plan"] == pytest.approx(t["total_seconds"] / c["total_plans"])
        assert t["sec_per_executed_model_step"] == pytest.approx(t["total_seconds"] / c["total_executed_model_steps"])
        assert t["sec_per_executed_env_step"] == pytest.approx(t["total_seconds"] / c["total_executed_env_steps"])
        assert t["sec_per_cem_iter_batch"] == pytest.approx(t["plan_seconds"] / c["total_cem_iters"])
        assert t["sec_per_cem_iter_per_goal"] == pytest.approx(t["plan_seconds"] / (c["total_cem_iters"] * 2))
        assert t["first_iter_seconds"] is not None and t["steady_sec_per_cem_iter_batch"] is not None
        assert t["steady_sec_per_plan"] is not None and t["ms_per_imagined_model_step"] >= 0.0
        assert len(t["replan_plan_seconds"]) == n_rep and len(t["cem_iter_seconds"]) == n_rep
        assert len(r["cem_cost"]["final_per_goal_cost"]) == 2
        assert r["cem_cost"]["init_mean_cost"] is not None and r["cem_cost"]["final_mean_cost"] is not None
        for k in ("pos_error_px", "pusher_pos_error_px", "block_pos_error_px", "block_angle_error_deg",
                  "init_state_dist", "best_state_dist", "state_dist_reduction"):
            assert len(r[k]["per_goal"]) == 2 and np.isfinite(r[k]["mean"])
        assert r["action_stats"]["l2_norm_mean"] >= 0.0
    assert len(loaded["mpc"]["by_replan"]["mean_state_dist"]) == loaded["mpc"]["replans"]
    assert len(loaded["mpc"]["by_replan"]["cumulative_success_rate"]) == loaded["mpc"]["replans"]

    # 2. suite=viz records timing, counts, CEM costs, and single-goal error breakdowns.
    viz_res = evaluate(compose_cfg("eval", [
        f"run={run_dir}", "suite=viz", "suite.goal_index=1", "suite.modes=[open_loop,mpc]",
        "suite.max_replans=2", "suite.hold_seconds=0.5", "planner.opt_steps=2", "planner.num_samples=4",
        "planner.topk=2", f"results_dir={tmp_path / 'viz_results'}", "device=cpu",
    ]))
    assert viz_res["setup_seconds"] >= 0.0
    for mode in ("open_loop", "mpc"):
        rv = viz_res[mode]
        assert rv["seconds"] == pytest.approx(rv["timing"]["total_seconds"])
        assert rv["timing"]["media_seconds"] >= 0.0 and rv["timing"]["sec_per_plan"] >= 0.0
        assert rv["counts"]["n_goals"] == 1
        assert np.isfinite(rv["pos_error_px"]) and np.isfinite(rv["block_angle_error_deg"])
        assert np.isfinite(rv["best_state_dist"]) and rv["best_state_dist"] <= rv["state_dist"] + 1e-6
    assert plan_res["open_loop"]["seconds"] == pytest.approx(loaded["open_loop"]["seconds"])


def test_eval_cli_flag_insertion_perf_cpu_bf16_and_fused_resume(tmp_path):
    """eval._first_override_index keeps Hydra flags first, perf resolves CPU bf16 to fp32, and load_checkpoint aligns fused step tensors."""
    from kwm.eval import _first_override_index
    from kwm.perf import configure_precision
    from kwm.runs import load_checkpoint, save_checkpoint

    # 1. Hydra CLI flags stay ahead of positional overrides when run= injects model=<name>.
    assert _first_override_index(["--cfg", "job", "run=runs/x"]) == 2
    assert _first_override_index(["-m", "run=runs/x", "suite.seed=1,2"]) == 1
    assert _first_override_index(["--config-dir=/tmp", "--resolve", "run=runs/x"]) == 2
    assert _first_override_index(["run=runs/x", "suite=diagnostics"]) == 0

    # 2. Explicit perf.precision=bf16 on CPU resolves honestly to fp32 with autocast disabled.
    resolved, amp = configure_precision("bf16", torch.device("cpu"))
    assert resolved == "fp32" and not amp["enabled"]

    # 3. load_checkpoint applies active fused flag before load_state_dict and keeps step on CPU for unfused AdamW.
    m1 = torch.nn.Linear(4, 2)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3, fused=True)
    m1(torch.randn(2, 4)).sum().backward()
    opt1.step()
    ckpt = save_checkpoint(tmp_path, m1, [opt1], epoch=1, step=1)

    m2 = torch.nn.Linear(4, 2)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, fused=False)
    load_checkpoint(ckpt, m2, [opt2], map_location="cpu")
    assert opt2.param_groups[0]["fused"] is False
    for p in m2.parameters():
        assert opt2.state[p]["step"].device.type == "cpu"
    m2(torch.randn(2, 4)).sum().backward()
    opt2.step()


def test_plan_viz_schema_cache_corrupt_env_and_dino_wm_mpc_validation(fake_pusht, fake_dino, tmp_path):
    """Plan/viz enforce __post_init__, check_cache catches EOFError/IndexError, SerialBatchEnv checks n/T, and dino_wm validates alpha/MPC."""
    from kwm.data.datasets import PushTTrajectories, read_video
    from kwm.envs.base import SerialBatchEnv
    from kwm.eval import evaluate
    from kwm.models.dino_wm import CEMConfig, DinoWM
    from kwm.models.dino_wm.planning import plan_mpc

    # 1. PlanSuiteConfig / VizSuiteConfig __post_init__ catches bad media settings at startup.
    for suite, bad_ovr, match in (
        ("plan", "suite.scale=0", "scale"),
        ("plan", "suite.fps=0", "fps"),
        ("viz", "suite.hold_seconds=-1", "hold_seconds"),
    ):
        cfg = compose_cfg("eval", [
            f"data.root={fake_pusht}", f"suite={suite}", bad_ovr,
            f"results_dir={tmp_path / 'bad_suite'}", "device=cpu", *TINY_MODEL, *TINY_CEM,
        ])
        with pytest.raises(ValueError, match=match):
            evaluate(cfg)

    # 2. check_cache catches 0-byte (EOFError) and 0-D (IndexError) .npy files as unreadable; read_video([]) is 4D.
    cache_dir = tmp_path / "corrupt_cache"
    split_cache = cache_dir / "val"
    split_cache.mkdir(parents=True)
    (split_cache / "episode_00000.npy").write_bytes(b"")             # 0-byte -> EOFError
    np.save(split_cache / "episode_00001.npy", np.array(1.0))        # 0-D -> IndexError on .shape[0]
    with pytest.raises(FileNotFoundError, match="2 unreadable"):
        PushTTrajectories(fake_pusht / "val", cache_dir=cache_dir, n_episodes=2)
    empty_vid = read_video(fake_pusht / "val" / "obses" / "episode_000.mp4", frames=[])
    assert empty_vid.shape == (0, 0, 0, 3)

    # 3. SerialBatchEnv rejects n < 1 and step() with T = 0.
    with pytest.raises(ValueError, match="n must be >= 1"):
        SerialBatchEnv(PushTEnv, 0)
    benv = SerialBatchEnv(PushTEnv, 1)
    with pytest.raises(ValueError, match="T=0"):
        benv.step(np.zeros((1, 0, 2), dtype=np.float32))

    # 4. CEMConfig rejects alpha < 0, and dino_wm plan_mpc validates n_taken_actions / max_replans.
    with pytest.raises(ValueError, match="alpha"):
        CEMConfig(alpha=-0.1)
    dm = DinoWM.from_config({"name": "dino_wm", "load_encoder": False, "visual_dim": 8, "depth": 1, "heads": 2,
                             "dim_head": 4, "mlp_dim": 16})
    dummy_obs = {"visual": torch.zeros(1, 1, 196, 8), "proprio": torch.zeros(1, 1, 4)}
    with pytest.raises(ValueError, match="n_taken_actions"):
        plan_mpc(dm, None, dummy_obs, dummy_obs, CEMConfig(horizon=5, topk=2, num_samples=4, opt_steps=1), n_taken_actions=0)
    with pytest.raises(ValueError, match="max_replans"):
        plan_mpc(dm, None, dummy_obs, dummy_obs, CEMConfig(horizon=5, topk=2, num_samples=4, opt_steps=1), max_replans=0)
