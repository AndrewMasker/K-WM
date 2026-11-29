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
from kwm.suites.suites import denormalize_actions, sample_goal_segments

from .conftest import ROOT, FakeDino

# Hydra overrides that shrink DINO-WM to a few hundred parameters, so training
# and planning take seconds on CPU. visual_dim=8 matches FakeDino's tokens.
TINY_MODEL = ["model.visual_dim=8", "model.depth=1", "model.heads=2", "model.dim_head=4", "model.mlp_dim=16",
              "model.dropout=0.0"]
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


def test_cache_round_trip(fake_pusht, tmp_path):
    """Cached tokens equal encoding the video on the fly (up to float16 rounding), and reruns skip done episodes."""
    enc = DinoV2Encoder(backbone=FakeDino())                             # the real encoder wrapper around the fake backbone
    assert build_cache(fake_pusht, tmp_path, enc, batch_size=16) == 5    # 3 train + 2 val episodes written
    assert build_cache(fake_pusht, tmp_path, enc) == 0                   # already cached
    tokens = torch.load(tmp_path / "val" / "episode_00001.pt")           # one cached episode
    # Every env step, 196 patches, FakeDino width, half precision
    assert tokens.shape == (40, 196, 8) and tokens.dtype == torch.float16

    # Window 3 from the cache...
    from_cache = PushTWindows(PushTTrajectories(fake_pusht / "val", cache_dir=tmp_path))[3]
    from_video = PushTWindows(PushTTrajectories(fake_pusht / "val"))[3]  # ...and the same window from video
    assert from_cache["obs"]["visual"].shape == (4, 196, 8)
    # Equal up to float16 rounding
    assert torch.allclose(from_cache["obs"]["visual"], enc(from_video["obs"]["visual"]), atol=1e-2)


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
    # model.* overrides on the command line apply on top of the run's saved config.
    from kwm.runs import load_run
    _, plain = load_run(tmp_path, overrides=["model.fused_attention=false"])
    assert plain.cfg.fused_attention is False
    with pytest.raises(Exception, match="dpeth"):              # and are checked like any model setting
        load_run(tmp_path, overrides=["model.dpeth=4"])
    (json_path,) = (tmp_path / "results").glob("*.json")      # a results file was written...
    folder = Path(res["episodes_dir"])                        # ...beside a folder of the same name
    assert folder == json_path.with_suffix("")
    # One episode per goal and mode
    assert sorted(p.name for p in folder.glob("*.npz")) == [f"goal{i:02d}_{m}.npz" for i in (0, 1) for m in ("mpc", "open_loop")]
    check_saved_episode(folder / "goal01_mpc.npz", res["mpc"], 1, frameskip=5)
    check_saved_episode(folder / "goal00_open_loop.npz", res["open_loop"], 0, frameskip=5)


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


def test_eval_from_released_style_config(fake_pusht, fake_dino, tmp_path):
    """experiment=dino_wm_pusht with no run folder: the model comes from the config (and model.checkpoint)."""
    from kwm.eval import evaluate

    cfg = compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan", f"data.root={fake_pusht}", "suite.n_goals=2",
                               "suite.modes=[open_loop]", "suite.sim_early_stop=true", f"results_dir={tmp_path}",
                               "device=cpu", *TINY_MODEL, *TINY_CEM])
    res = evaluate(cfg)                             # model from the config, no run folder
    assert "open_loop" in res and "mpc" not in res  # only the requested mode ran


def test_viz_suite_writes_video_for_one_goal(fake_pusht, fake_dino, tmp_path):
    """suite=viz plans one goal in both modes and writes a readable mp4 and a PNG for each."""
    import av
    import cv2

    from kwm.eval import evaluate
    from kwm.suites.suites import setup_goals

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
    """experiment=dino_wm_pusht yields DINO-WM's planner, model and suite settings; the schema rejects bad types."""
    cfg = compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan"])            # no overrides: the real defaults
    assert OmegaConf.to_container(cfg.planner) == {"name": "dino_wm_cem", "horizon": 5, "num_samples": 300, "topk": 30,
                                                     "opt_steps": 30, "var_scale": 1.0, "alpha": 1.0,
                                                     "chunk_size": 100}
    assert cfg.model.n_patches == 196 and cfg.model.proprio_dim == 4 and cfg.model.frameskip == 5
    assert cfg.model.depth == 6 and cfg.model.fused_attention                        # defaults from DinoWMConfig
    assert "norm" not in cfg.model                                                   # the old norm group is gone
    assert cfg.suite.n_goals == 50 and cfg.suite.seed == 99 and cfg.suite.env.goal_horizon == 5
    with pytest.raises(Exception):                                                   # a non-integer batch size must be rejected
        compose_cfg("train", ["experiment=dino_wm_pusht", "train.batch_size=lots"])  # typed by the schema


@pytest.mark.parametrize("override", ["model.dpeth=4", "model.depth=deep", "planner.top_k=5", "planner.opt_steps=many"])
def test_model_and_planner_settings_are_checked_against_their_dataclasses(override):
    """DinoWMConfig and CEMConfig are the schemas: a misspelled key or a wrong type fails when composing."""
    with pytest.raises(Exception):
        compose_cfg("eval", ["experiment=dino_wm_pusht", "suite=plan", override])


def test_defaults_run_dino_wm_without_naming_an_experiment():
    """Plain `python -m kwm.train` / `kwm.eval` compose DINO-WM on Push-T with the plan suite."""
    t = compose_cfg("train", [])
    assert (t.name, t.model.name, t.data.name, t.train.batch_size) == ("dino_wm_pusht", "dino_wm", "pusht", 32)
    e = compose_cfg("eval", [])
    assert (e.model.name, e.planner.name, e.suite.name) == ("dino_wm", "dino_wm_cem", "plan")


def test_run_overrides_follow_the_run_model():
    """With run=, model.* and data.* overrides are kept for load_run; swapping a group is refused."""
    from kwm.eval import run_overrides

    cli = ["run=runs/x", "model.fused_attention=false", "+data.root=/mnt/pusht", "suite=viz", "planner.opt_steps=4"]
    assert run_overrides("runs/x", cli) == ["model.fused_attention=false", "data.root=/mnt/pusht"]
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
