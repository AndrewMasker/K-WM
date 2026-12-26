"""Offline CPU tests for kwm/split_panels.py: splitting suite=viz and suite=plan outputs into single panels.

Run with: ``uv run pytest tests/test_split_panels.py``
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import av
import cv2
import numpy as np
import pytest

from kwm.eval import evaluate
from kwm.split_panels import HEADER, main, split_panels
from kwm.suites.episodes import load_episode, replay
from tests.test_pipeline import TINY_CEM, TINY_MODEL, compose_cfg


def _decode_mp4(path: Path) -> list[np.ndarray]:
    """Decode every frame of an MP4 into a list of (H, W, 3) uint8 RGB arrays."""
    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


def _read_png_rgb(path: Path) -> np.ndarray:
    """Read a PNG into a (H, W, 3) uint8 RGB array."""
    bgr = cv2.imread(str(path))
    assert bgr is not None, f"failed to read {path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _run_tiny_viz(fake_pusht: Path, tmp_path: Path, goal_index: int = 1,
                  modes: str = "[open_loop,mpc]", hold_seconds: float = 0.5) -> tuple[Path, dict]:
    """Run a tiny CPU suite=viz evaluation and return ``(results_dir, results_dict)``."""
    cfg = compose_cfg("eval", [
        "experiment=dino_wm_pusht", "suite=viz", f"data.root={fake_pusht}",
        f"suite.goal_index={goal_index}", f"suite.modes={modes}", "suite.max_replans=2",
        f"suite.hold_seconds={hold_seconds}", f"results_dir={tmp_path}", "device=cpu",
        *TINY_MODEL, *TINY_CEM,
    ])
    res = evaluate(cfg)
    return Path(res["episodes_dir"]), res


def _run_tiny_plan(fake_pusht: Path, tmp_path: Path, n_goals: int = 2,
                   visualize: bool = True) -> tuple[Path, dict]:
    """Run a tiny CPU suite=plan evaluation and return ``(results_dir, results_dict)``."""
    cfg = compose_cfg("eval", [
        "experiment=dino_wm_pusht", "suite=plan", f"data.root={fake_pusht}",
        f"suite.n_goals={n_goals}", "suite.modes=[open_loop,mpc]", "suite.max_replans=1",
        f"suite.visualize={'true' if visualize else 'false'}", "suite.hold_seconds=0.3",
        f"results_dir={tmp_path}", "device=cpu", *TINY_MODEL, *TINY_CEM,
    ])
    res = evaluate(cfg)
    return Path(res["episodes_dir"]), res


# ------------------------------------------------------- viz and plan splits


def test_split_panels_viz_clean_default_and_non_overwriting_folders(fake_pusht, fake_dino, tmp_path):
    """Default split writes clean single panels into a fresh timestamped folder inside results_dir and never overwrites."""
    res_dir, res = _run_tiny_viz(fake_pusht, tmp_path, goal_index=1, modes="[open_loop,mpc]", hold_seconds=0.5)

    r1 = split_panels(res_dir)
    assert r1.out_dir.parent == res_dir                           # placed inside the results folder
    assert r1.out_dir.name.startswith("panels_")
    assert r1.goals == [1] and r1.modes == ["open_loop", "mpc"]
    assert r1.sources == {(1, "open_loop"): "npz", (1, "mpc"): "npz"}
    expected_names = sorted([
        "goal01_start.png",
        "goal01_goal.png",
        "goal01_open_loop_final.png",
        "goal01_open_loop.mp4",
        "goal01_mpc_final.png",
        "goal01_mpc.mp4",
    ])
    assert sorted(p.name for p in r1.files) == expected_names
    assert sorted(p.name for p in r1.out_dir.iterdir()) == expected_names

    # Clean frames match the exact nearest-neighbor enlarged raw simulator frames (no header, no corner text).
    ep_ol = load_episode(res_dir / "goal01_open_loop.npz")
    raw_ol = replay(ep_ol, goal=False)[0]["visual"]               # (26, 224, 224, 3)
    raw_goal = replay(ep_ol, goal=True)[0]["visual"][-1]          # (224, 224, 3)
    expect_start = cv2.resize(raw_ol[0], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    expect_goal = cv2.resize(raw_goal, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    expect_final = cv2.resize(raw_ol[-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    assert np.array_equal(_read_png_rgb(r1.out_dir / "goal01_start.png"), expect_start)
    assert np.array_equal(_read_png_rgb(r1.out_dir / "goal01_goal.png"), expect_goal)
    assert np.array_equal(_read_png_rgb(r1.out_dir / "goal01_open_loop_final.png"), expect_final)

    # Single-panel videos have only one 448x448 panel (no goal panel beside it, no header) and keep hold_seconds.
    for mode in ("open_loop", "mpc"):
        frames = _decode_mp4(r1.out_dir / f"goal01_{mode}.mp4")
        assert frames[0].shape == (448, 448, 3)
        assert len(frames) == res[mode]["env_steps"] + 1 + 5      # 0.5 s hold at 10 fps = 5 frames

    # Running a second time (even in the same second, and passing results.json directly) creates a new folder.
    r2 = split_panels(res_dir / "results.json")
    assert r2.out_dir.parent == res_dir
    assert r2.out_dir != r1.out_dir                               # earlier run is untouched
    assert sorted(p.name for p in r1.out_dir.iterdir()) == expected_names
    assert sorted(p.name for p in r2.out_dir.iterdir()) == expected_names


def test_split_panels_plan_filters_and_visualize_false(fake_pusht, fake_dino, tmp_path):
    """plan outputs split every goal (even with suite.visualize=false) and support --goals / --modes filters."""
    res_dir, _ = _run_tiny_plan(fake_pusht, tmp_path, n_goals=2, visualize=False)
    assert not list(res_dir.glob("*.mp4")) and not list(res_dir.glob("*.png"))

    full = split_panels(res_dir)
    assert full.goals == [0, 1] and full.modes == ["open_loop", "mpc"]
    assert len(full.files) == 2 * (2 + 2 * 2)                     # 2 goals x (start + goal + 2 modes x (final + mp4))

    subset = split_panels(res_dir, goals=[1], modes=["mpc"], prefix="mpc_only")
    assert subset.out_dir.parent == res_dir and subset.out_dir.name.startswith("mpc_only_")
    assert subset.goals == [1] and subset.modes == ["mpc"]
    assert sorted(p.name for p in subset.files) == [
        "goal01_goal.png",
        "goal01_mpc.mp4",
        "goal01_mpc_final.png",
        "goal01_start.png",
    ]


# -------------------------------------------- headers, labels and resolution


def test_split_panels_headers_labels_and_render_size(fake_pusht, fake_dino, tmp_path):
    """--headers adds a 40px fitted header, --labels draws corner text, and --render-size renders natively."""
    res_dir, res = _run_tiny_viz(fake_pusht, tmp_path, goal_index=0, modes="[open_loop,mpc]", hold_seconds=0.5)

    clean = split_panels(res_dir, hold_seconds=0.0)
    annotated = split_panels(res_dir, headers=True, labels=True, hold_seconds=0.0)
    hires = split_panels(res_dir, render_size=512, hold_seconds=0.0)

    # Headers add HEADER px above the 448x448 panel; labels modify the top-left corner pixels.
    clean_start = _read_png_rgb(clean.out_dir / "goal00_start.png")
    ann_start = _read_png_rgb(annotated.out_dir / "goal00_start.png")
    assert ann_start.shape == (448 + HEADER, 448, 3)
    assert np.all(ann_start[:HEADER, -5:] == 30)                  # dark grey header bar background
    assert not np.array_equal(ann_start[HEADER : HEADER + 35, :80], clean_start[:35, :80])  # corner label drawn
    assert np.array_equal(ann_start[HEADER + 40 :, :], clean_start[40:, :])                 # rest of frame identical

    # MPC video with long status/outcome header fits inside the single 448px panel with hold_seconds=0.
    mpc_frames = _decode_mp4(annotated.out_dir / "goal00_mpc.mp4")
    assert mpc_frames[0].shape == (448 + HEADER, 448, 3)
    assert len(mpc_frames) == res["mpc"]["env_steps"] + 1         # hold_seconds=0 -> no trailing repeats

    # render_size=512 defaults scale to 1 and renders 512x512 natively.
    assert _read_png_rgb(hires.out_dir / "goal00_goal.png").shape == (512, 512, 3)
    assert _decode_mp4(hires.out_dir / "goal00_open_loop.mp4")[0].shape == (512, 512, 3)


def test_split_panels_video_state_dist_and_outcome_composable(tmp_path):
    """--state-dist (live red->green), --outcome (final+held green/red), and both composed work on videos only."""
    from kwm.envs.pusht import PushTEnv
    from kwm.suites.episodes import env_settings, save_episode

    # Build two deterministic episodes: goal 42 succeeds at t=T (starts outside threshold, ends inside); goal 43 never reaches goal.
    res_dir = tmp_path / "badges_viz"
    res_dir.mkdir()
    env = PushTEnv()
    init_state = np.array([150.0, 150.0, 300.0, 300.0, 0.5, 0.0, 0.0], dtype=np.float32)
    actions = np.tile(np.array([[0.3, 0.0]], dtype=np.float32), (4, 1))
    _, states = env.rollout(0, init_state, actions)
    pass_goal = states[-1]                                        # outside threshold at t=0, inside at t=T
    fail_goal = init_state.copy(); fail_goal[0] += 250.0          # far away throughout -> outside threshold on every frame
    assert not PushTEnv.eval_state(pass_goal, states[0])["success"]
    assert PushTEnv.eval_state(pass_goal, states[-1])["success"]
    assert not PushTEnv.eval_state(fail_goal, states[-1])["success"]

    env_json = env_settings({"render_size": 224, "with_velocity": True, "with_target": True})
    for idx, g_state, succ in ((42, pass_goal, True), (43, fail_goal, False)):
        save_episode(
            res_dir / f"goal{idx:02d}_open_loop.npz",
            goal_index=idx, mode="open_loop", seed=0, init_state=init_state, goal_state=g_state,
            goal_actions=actions, actions=actions, states=states, replan_starts=np.array([0]),
            plans=np.zeros((1, 1, 10), dtype=np.float32), plans_env=actions[None],
            success=succ, state_dist=float(np.linalg.norm(g_state - states[-1])), env=env_json,
        )

    def _corner_slice(frame: np.ndarray, corner: str) -> np.ndarray:
        """Return the 60x260 corner region where the video badge sits on a 448x448 frame."""
        ys = slice(0, 60) if corner.startswith("top") else slice(-60, None)
        xs = slice(0, 260) if corner.endswith("left") else slice(-260, None)
        return frame[ys, xs].astype(np.int32)

    clean = split_panels(res_dir, hold_seconds=0.3)
    dist_only = split_panels(res_dir, state_dist=True, hold_seconds=0.3)
    out_only = split_panels(res_dir, outcome=True, hold_seconds=0.3)
    both = split_panels(res_dir, state_dist=True, outcome=True, hold_seconds=0.3)

    # PNGs are untouched by both flags (videos only).
    for run in (dist_only, out_only, both):
        for name in ("goal42_start.png", "goal42_goal.png", "goal42_open_loop_final.png"):
            assert np.array_equal(_read_png_rgb(run.out_dir / name), _read_png_rgb(clean.out_dir / name))

    # 1. --state-dist alone: red dist badge when outside threshold, flipping to green once inside.
    d_pass = _decode_mp4(dist_only.out_dir / "goal42_open_loop.mp4")
    d_fail = _decode_mp4(dist_only.out_dir / "goal43_open_loop.mp4")
    assert len(d_pass) == len(states) + 3                         # T + 1 frames + 0.3 s hold at 10 fps
    bl_d0 = _corner_slice(d_pass[0], "bottom-left")
    bl_d_end = _corner_slice(d_pass[-1], "bottom-left")
    bl_d_fail = _corner_slice(d_fail[-1], "bottom-left")
    assert np.sum((bl_d0[..., 0] - bl_d0[..., 1]) > 40) > 20      # red dist on frame 0 (outside threshold)
    assert np.sum((bl_d0[..., 1] - bl_d0[..., 0]) > 40) == 0      # no green on frame 0
    assert np.sum((bl_d_end[..., 1] - bl_d_end[..., 0]) > 40) > 20  # green dist on final frame (inside threshold)
    assert np.sum((bl_d_end[..., 0] - bl_d_end[..., 1]) > 40) == 0  # no red on passing final frame
    assert np.sum((bl_d_fail[..., 0] - bl_d_fail[..., 1]) > 40) > 20  # stays red on failing episode

    # 2. --outcome alone: frames 0..T-1 have NO badge; final frame + held frames show green SUCCESS or red FAIL.
    o_pass = _decode_mp4(out_only.out_dir / "goal42_open_loop.mp4")
    o_fail = _decode_mp4(out_only.out_dir / "goal43_open_loop.mp4")
    bl_o0 = _corner_slice(o_pass[0], "bottom-left")
    assert np.sum(bl_o0.mean(axis=-1) < 100) == 0                 # no dark badge on frame 0
    for f in o_pass[len(states) - 1 :]:                           # final frame + all 3 held frames
        bl = _corner_slice(f, "bottom-left")
        assert np.sum((bl[..., 1] - bl[..., 0]) > 40) > 30        # green SUCCESS
    for f in o_fail[len(states) - 1 :]:                           # final frame + all 3 held frames
        bl = _corner_slice(f, "bottom-left")
        assert np.sum((bl[..., 0] - bl[..., 1]) > 40) > 20        # red FAIL

    # 3. --state-dist --outcome composed: dist only on frame 0 (narrower box), then composed SUCCESS/FAIL + dist on final + held.
    b_pass = _decode_mp4(both.out_dir / "goal42_open_loop.mp4")
    b_fail = _decode_mp4(both.out_dir / "goal43_open_loop.mp4")
    bl_b0 = _corner_slice(b_fail[0], "bottom-left")
    bl_b_pass_end = _corner_slice(b_pass[-1], "bottom-left")
    bl_b_fail_end = _corner_slice(b_fail[-1], "bottom-left")
    assert np.sum((bl_b0[..., 0] - bl_b0[..., 1]) > 40) > 20      # red live dist on frame 0
    assert np.sum(bl_b_fail_end.mean(axis=-1) < 100) > np.sum(bl_b0.mean(axis=-1) < 100)  # wider box once "FAIL  " is added
    assert np.sum((bl_b_pass_end[..., 1] - bl_b_pass_end[..., 0]) > 40) > 40  # green SUCCESS + dist
    assert np.sum((bl_b_fail_end[..., 0] - bl_b_fail_end[..., 1]) > 40) > 40  # red FAIL + dist

    # 4. --badge-corner places the badge in the requested quadrant, below --headers when combined.
    top_right = split_panels(res_dir, goals=[42], state_dist=True, outcome=True, badge_corner="top-right",
                             headers=True, hold_seconds=0.0)
    tr_frames = _decode_mp4(top_right.out_dir / "goal42_open_loop.mp4")
    assert tr_frames[0].shape == (448 + HEADER, 448, 3)
    tr_corner = _corner_slice(tr_frames[-1][HEADER:], "top-right")
    assert np.sum((tr_corner[..., 1] - tr_corner[..., 0]) > 40) > 40


# --------------------------------------------------- media-cropping fallback


def test_split_panels_media_fallback_and_video_only(fake_pusht, fake_dino, tmp_path):
    """When .npz files are absent (or source='media'), panels are cropped cleanly from existing .mp4 and .png files."""
    res_dir, res = _run_tiny_viz(fake_pusht, tmp_path, goal_index=1, modes="[open_loop]", hold_seconds=0.4)

    # Copy only media + results.json + config.yaml (no .npz) to test automatic fallback.
    media_dir = tmp_path / "media_only"
    media_dir.mkdir()
    for name in ("results.json", "config.yaml", "goal01_open_loop.mp4", "goal01_open_loop.png"):
        shutil.copy2(res_dir / name, media_dir / name)

    out_clean = split_panels(media_dir)
    assert out_clean.sources == {(1, "open_loop"): "media"}
    assert _read_png_rgb(out_clean.out_dir / "goal01_start.png").shape == (448, 448, 3)
    assert _read_png_rgb(out_clean.out_dir / "goal01_goal.png").shape == (448, 448, 3)
    assert _read_png_rgb(out_clean.out_dir / "goal01_open_loop_final.png").shape == (448, 448, 3)
    frames = _decode_mp4(out_clean.out_dir / "goal01_open_loop.mp4")
    assert frames[0].shape == (448, 448, 3)
    assert len(frames) == res["open_loop"]["env_steps"] + 1 + 4   # preserves source video's 0.4 s hold

    # Media cropping with --headers redraws fitted headers using results.json metadata.
    out_hdr = split_panels(media_dir, source="media", headers=True)
    assert _read_png_rgb(out_hdr.out_dir / "goal01_open_loop_final.png").shape == (448 + HEADER, 448, 3)
    assert _decode_mp4(out_hdr.out_dir / "goal01_open_loop.mp4")[0].shape == (448 + HEADER, 448, 3)

    # Replay-only options fail loudly even under source='auto' when .npz is absent.
    for kw in ({"state_dist": True}, {"outcome": True}, {"render_size": 512}, {"scale": 3}, {"hold_seconds": 0.0}):
        with pytest.raises(ValueError, match="requires goal01_open_loop.npz"):
            split_panels(media_dir, **kw)

    # Video-only folder (no .npz and no .png) still extracts start, final, goal PNGs and single-panel MP4.
    (media_dir / "goal01_open_loop.png").unlink()
    out_vid = split_panels(media_dir)
    assert sorted(p.name for p in out_vid.files) == [
        "goal01_goal.png",
        "goal01_open_loop.mp4",
        "goal01_open_loop_final.png",
        "goal01_start.png",
    ]


# ---------------------------------------------- validation, --out and CLI


def test_split_panels_out_protection_and_cli_entry_point(fake_pusht, fake_dino, tmp_path):
    """Explicit --out refuses to overwrite a non-empty folder unless --overwrite is set; CLI main() works end to end."""
    res_dir, _ = _run_tiny_viz(fake_pusht, tmp_path, goal_index=0, modes="[open_loop]", hold_seconds=0.2)
    target = tmp_path / "custom_panels"

    main([str(res_dir), "--out", str(target), "--state-dist", "--outcome", "--badge-corner", "bottom-right", "--hold-seconds", "0"])
    assert (target / "goal00_goal.png").is_file() and (target / "goal00_open_loop.mp4").is_file()

    with pytest.raises(FileExistsError, match="not empty"):
        split_panels(res_dir, out=target)                         # protects existing files by default

    re_run = split_panels(res_dir, out=target, overwrite=True, hold_seconds=0.0)
    assert re_run.out_dir == target


def test_split_panels_validation_fails_loudly_without_leaving_empty_folders(fake_pusht, fake_dino, tmp_path):
    """Wrong suite, missing goals/modes, bad sizes, and incompatible source options raise cleanly."""
    # Wrong suite in results.json.
    wrong = tmp_path / "rollout_dir"
    wrong.mkdir()
    (wrong / "results.json").write_text(json.dumps({"suite": "rollout"}))
    with pytest.raises(ValueError, match="suite='rollout'"):
        split_panels(wrong)

    # Empty folder with no goal files.
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no goal"):
        split_panels(empty)

    # Real viz folder: check bad filters and option combinations leave zero stray panels_* folders behind.
    res_dir, _ = _run_tiny_viz(fake_pusht, tmp_path, goal_index=0, modes="[open_loop]", hold_seconds=0.0)
    before = set(res_dir.iterdir())
    with pytest.raises(ValueError, match="not found"):
        split_panels(res_dir, goals=[99])
    with pytest.raises(ValueError, match="not found"):
        split_panels(res_dir, modes=["mpc"])
    with pytest.raises(ValueError, match="unknown mode"):
        split_panels(res_dir, modes=["openloop"])
    with pytest.raises(ValueError, match="badge_corner"):
        split_panels(res_dir, state_dist=True, badge_corner="center")
    with pytest.raises(ValueError, match="source='media'"):
        split_panels(res_dir, source="media", state_dist=True)
    with pytest.raises(ValueError, match="source='media'"):
        split_panels(res_dir, source="media", outcome=True)
    with pytest.raises(ValueError, match="even integer"):
        split_panels(res_dir, render_size=225)
    with pytest.raises(ValueError, match="source='media'"):
        split_panels(res_dir, source="media", render_size=512)
    with pytest.raises(ValueError, match="scale"):
        split_panels(res_dir, scale=0)
    assert set(res_dir.iterdir()) == before                       # failed calls never leave empty folders behind


def test_goal_metadata_reads_plan_env_steps_and_tiny_badge_does_not_wrap():
    """suite=plan metadata reads executed_env_steps_per_goal, and _draw_corner_badge stays in-bounds on 4x4 frames."""
    from kwm.split_panels import _draw_corner_badge, _goal_metadata

    plan_json = {
        "suite": "plan",
        "goal_indices": [3, 7],
        "open_loop": {
            "success": [False, True],
            "state_dist": [42.0, 10.5],
            "counts": {"executed_env_steps_per_goal": 25},
        },
    }
    meta = _goal_metadata(plan_json, 7, "open_loop")
    assert meta == {"success": True, "state_dist": 10.5, "env_steps": 25}

    tiny = np.full((4, 4, 3), 200, dtype=np.uint8)
    for corner in ("top-left", "top-right", "bottom-left", "bottom-right"):
        out = _draw_corner_badge(tiny, "d=12.3px", (255, 255, 255), corner=corner)
        assert np.array_equal(out, tiny)                          # margin > frame size: clean no-op, no wraparound
