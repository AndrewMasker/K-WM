"""The viz suite: plan one Push-T goal and record what happened as a video.

    python -m kwm.eval suite=viz suite.goal_index=7 \
        model.checkpoint=checkpoints/pusht/model_latest.pth

kwm/registry.py calls ``run`` for ``suite=viz``. It runs exactly what the
plan suite (kwm/suites/plan.py) runs for one goal: the same DINO-WM goal
sampling (seed 99, so ``goal_index=i`` is goal i of the plan suite's 50), the
same start and goal frames, the same planner and the same success test.
Nothing is recorded during planning. ``ReplayFromStart`` replays the whole
action sequence from the start on every execute, so after the last one its
``last_obs`` already holds every frame of the episode, and those frames are
what gets written.

For each mode in ``suite.modes`` it writes, into the folder
``results/<name>_viz_<time>/`` beside the results JSON:

- ``goal<i>_<mode>.npz``: the saved episode (kwm/suites/episodes.py), the
  same file the plan suite writes for every goal (as it does the mp4 and PNG
  below, unless ``suite.visualize=false``).
- ``goal<i>_<mode>.mp4``: the executed episode beside the
  goal image, with the step, the replan (MPC) and the outcome in a header.
  The last frame is held for ``hold_seconds``.
- ``goal<i>_<mode>.png``: start, final and goal frames side
  by side, for a quick look without playing the video.

The returned dict (written to JSON by kwm/eval.py) has, per mode, the
success flags, state/position/angle error breakdowns, action stats, CEM cost
curves, work counts, timing breakdown, and the paths of the three files.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from kwm.progress import log, stage
from kwm.suites.common import cem_config, out_stem, run_mode, save_episodes, setup_goals

HEADER = 40              # px of header bar above the panels, after scaling
WHITE = (255, 255, 255)  # RGB
GREEN = (60, 200, 90)    # header text on success
RED = (230, 70, 70)      # header text on failure


def run(cfg, model, device: torch.device) -> dict[str, Any]:
    """Plan goal ``suite.goal_index`` in each of ``suite.modes`` and write a video and a summary image per mode."""
    s = cfg.suite                                            # configs/suite/viz.yaml
    i = int(s.goal_index)
    if i < 0:
        raise ValueError(f"suite.goal_index must be >= 0, got {i}")
    valid = ("open_loop", "mpc")
    bad = [m for m in s.modes if m not in valid]
    if bad:                                                  # fail loudly before replaying goals
        raise ValueError(f"unknown planning mode(s) {bad}; expected a subset of {list(valid)}")
    if s.max_replans is not None and int(s.max_replans) < 1:  # 0 replans would execute nothing and leave runner.last_obs None
        raise ValueError(f"suite.max_replans must be >= 1 or null, got {s.max_replans}")
    if int(s.chunks_per_replan) < 1:
        raise ValueError(f"suite.chunks_per_replan must be >= 1, got {s.chunks_per_replan}")
    cem = cem_config(cfg.planner, model)                     # checks the planner and model contract before the slow setup
    if "mpc" in s.modes and int(s.chunks_per_replan) > cem.horizon:
        raise ValueError(f"suite.chunks_per_replan ({s.chunks_per_replan}) must be <= planner.horizon ({cem.horizon})")
    if getattr(model, "encoder", None) is None:              # simulator always produces raw RGB frames
        raise ValueError("suite=viz requires an image encoder (model.encoder is None); "
                         "re-run with model.load_encoder=true")
    # Sample goals 0..i in DINO-WM's order and keep only goal i.
    t_setup = time.perf_counter()
    g = setup_goals(cfg, model, device, n=i + 1, keep=[i])
    setup_seconds = time.perf_counter() - t_setup
    model.eval()                                             # no dropout while planning
    goal = g.obs["visual"][0, -1]                            # (224, 224, 3) uint8: the goal image
    out_dir = out_stem(cfg)                                  # results/<name>_viz_<time>/ (holds results.json, config.yaml, media)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "goal_index": i,
        "goal_seed": int(g.seeds[0]),
        "seed": int(s.seed),
        "setup_seconds": float(setup_seconds),
        "suite_settings": {
            "modes": list(s.modes),
            "max_replans": None if s.max_replans is None else int(s.max_replans),
            "chunks_per_replan": int(s.chunks_per_replan),
            "sim_early_stop": bool(s.sim_early_stop),
            "frameskip": int(model.cfg.frameskip),
            "goal_horizon": int(s.env.goal_horizon),
        },
        "planner": OmegaConf.to_container(cfg.planner, resolve=True),
        "episodes_dir": str(out_dir),
    }

    for mode in s.modes:
        runner, m = run_mode(mode, cfg, model, g, cem, device)
        frames = runner.last_obs["visual"][0]                # (T + 1, 224, 224, 3): start, then every env step
        success, dist = bool(m["success"][0]), float(m["state_dist"][0])

        t_save = time.perf_counter()
        episode = save_episodes(out_dir, cfg, g, runner, m, mode, [i], model.cfg.frameskip)[0]
        save_seconds = time.perf_counter() - t_save
        t_media = time.perf_counter()
        with stage(f"[viz] {mode}: writing a {len(frames)}-frame video and summary image"):
            video, image = write_goal_media(out_dir, i, mode, frames, goal, success, dist, s, model.cfg.frameskip)
        media_seconds = time.perf_counter() - t_media
        se = m["state_errors"]
        timing = {
            **m["timing"],
            "save_episode_seconds": float(save_seconds),
            "media_seconds": float(media_seconds),
        }
        res: dict[str, Any] = {
            "success": success,
            "final_success": bool(se["final_success"][0]),
            "pos_success": bool(se["pos_success"][0]),
            "angle_success": bool(se["angle_success"][0]),
            "state_dist": dist,
            "pos_error_px": float(se["pos_error_px"]["per_goal"][0]),
            "pusher_pos_error_px": float(se["pusher_pos_error_px"]["per_goal"][0]),
            "block_pos_error_px": float(se["block_pos_error_px"]["per_goal"][0]),
            "block_angle_error_deg": float(se["block_angle_error_deg"]["per_goal"][0]),
            "init_state_dist": float(se["init_state_dist"]["per_goal"][0]),
            "best_state_dist": float(se["best_state_dist"]["per_goal"][0]),
            "best_state_dist_env_step": int(se["best_state_dist"]["env_step_per_goal"][0]),
            "state_dist_reduction": float(se["state_dist_reduction"]["per_goal"][0]),
            "env_steps": len(frames) - 1,
            "action_stats": m["action_stats"],
            "cem_cost": m["cem_cost"],
            "counts": m["counts"],
            "seconds": float(m["seconds"]),
            "timing": timing,
            "video": str(video),
            "image": str(image),
            "episode": episode,
        }
        if mode == "mpc":
            res["replans"] = int(m["replans"])
            r0 = m["replans_to_success"][0]
            res["replans_to_success"] = None if np.isinf(r0) else int(r0)
            if "by_replan" in se:
                res["by_replan"] = se["by_replan"]
        results[mode] = res
        log(f"[viz] goal {i} {mode}: {'SUCCESS' if success else 'FAIL'} (state dist {dist:.1f})")
        log(f"[viz]   video   {video}\n[viz]   image   {image}\n[viz]   episode {episode}")
    return results


run.requires_encoder = True                                  # simulator produces raw RGB images (read by kwm/eval.py)


def write_goal_media(folder: Path, goal_index: int, mode: str, frames: np.ndarray, goal: np.ndarray, success: bool,
                     dist: float, s, frameskip: int) -> tuple[Path, Path]:
    """Write one goal's ``goal<i>_<mode>.mp4`` and ``.png`` into ``folder``. Returns (video, image) paths.

    Shared by the viz suite (one goal) and the plan suite (every goal).
    ``frames`` is (T + 1, 224, 224, 3) uint8, the start then every env step;
    ``goal`` is the (224, 224, 3) goal image; ``s`` is the suite config (fps,
    scale, hold_seconds, chunks_per_replan).
    """
    # Env steps per replan, to label MPC frames; open loop is one "replan".
    per_replan = s.chunks_per_replan * frameskip if mode == "mpc" else len(frames)
    stem = folder / f"goal{goal_index:02d}_{mode}"
    video = write_video(stem.with_suffix(".mp4"), frames, goal, mode, success, dist, per_replan,
                        fps=s.fps, scale=s.scale, hold_seconds=s.hold_seconds)
    image = write_summary(stem.with_suffix(".png"), frames[0], frames[-1], goal, success, dist, scale=s.scale)
    return video, image


# ---------------------------------------------------------------- drawing


def _panel(frame: np.ndarray, label: str, scale: int) -> np.ndarray:
    """One (224, 224, 3) RGB frame, enlarged ``scale`` times, with a small label in its corner."""
    big = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    # Push-T's board is white, so plain dark text reads cleanly.
    cv2.putText(big, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    return big


def _with_header(panels: list[np.ndarray], text: str, color=WHITE) -> np.ndarray:
    """Panels side by side under a dark header bar holding ``text``. Returns (H, W, 3) RGB uint8."""
    row = np.concatenate(panels, axis=1)
    bar = np.full((HEADER, row.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(bar, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv2.LINE_AA)
    return np.concatenate([bar, row], axis=0)


def _outcome(success: bool, dist: float) -> str:
    return f"{'SUCCESS' if success else 'FAIL'}  (state dist {dist:.1f})"


def compose_frames(frames: np.ndarray, goal: np.ndarray, mode: str, success: bool, dist: float,
                   per_replan: int, scale: int = 2) -> np.ndarray:
    """The video's frames: (T + 1, H, W, 3) RGB, executed frame beside the goal, header on top.

    Frame t is the board after t env steps. For MPC the header also says which
    replan produced the step (replan r covers steps (r - 1) * per_replan + 1
    to r * per_replan). The outcome shows on the last frame only.
    """
    goal_panel = _panel(goal, "goal", scale)
    n = len(frames) - 1                                      # env steps executed
    out = []
    for t, f in enumerate(frames):
        text = f"{mode}   step {t}/{n}"
        if mode == "mpc" and t > 0:
            text += f"   replan {(t - 1) // per_replan + 1}"
        color = WHITE
        if t == n:                                           # the final state is what the success test judged
            text += "   " + _outcome(success, dist)
            color = GREEN if success else RED
        out.append(_with_header([_panel(f, "executed", scale), goal_panel], text, color))
    return np.stack(out)


def write_video(path: Path, frames: np.ndarray, goal: np.ndarray, mode: str, success: bool, dist: float,
                per_replan: int, fps: int = 10, scale: int = 2, hold_seconds: float = 1.0) -> Path:
    """Write the composed episode to an mp4 and return its path.

    H.264 when PyAV's FFmpeg has libx264 (plays in browsers and on phones),
    MPEG-4 Part 2 otherwise. Push-T runs at 10 Hz, so fps=10 is real time.
    """
    import av

    video = compose_frames(frames, goal, mode, success, dist, per_replan, scale)
    hold = int(round(hold_seconds * fps))                    # repeat the last frame so the outcome can be read
    video = np.concatenate([video, np.repeat(video[-1:], hold, axis=0)]) if hold > 0 else video
    h, w = video.shape[1:3]                                  # both even: 224 * scale and HEADER are even
    codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for f in video:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():                       # flush the encoder
            out.mux(packet)
    return path


def write_summary(path: Path, start: np.ndarray, final: np.ndarray, goal: np.ndarray, success: bool,
                  dist: float, scale: int = 2) -> Path:
    """Start, final and goal frames side by side with the outcome in the header, as a PNG."""
    img = _with_header([_panel(start, "start", scale), _panel(final, "final", scale), _panel(goal, "goal", scale)],
                       _outcome(success, dist), GREEN if success else RED)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))  # OpenCV writes BGR
    return path
