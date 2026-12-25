"""Split ``suite=viz`` or ``suite=plan`` outputs into individual panel images and videos.

Examples::

    # Split every goal and mode into a fresh timestamped folder inside the results dir
    python -m kwm.split_panels results/dino_wm_pusht_viz_20261211_120000
    # Split only goals 7 and 42 from a 50-goal plan run, rendered crisply at 512 px
    python -m kwm.split_panels results/dino_wm_pusht_plan_20261211_120000 --goals 7 42 --render-size 512
    # Include auto-fitted status/outcome header bars and corner labels
    python -m kwm.split_panels results/dino_wm_pusht_viz_20261211_120000 --headers --labels
    # Live per-frame state distance on videos, final SUCCESS/FAIL on last + held frames, or both composed
    python -m kwm.split_panels results/dino_wm_pusht_viz_20261211_120000 --state-dist
    python -m kwm.split_panels results/dino_wm_pusht_viz_20261211_120000 --outcome
    python -m kwm.split_panels results/dino_wm_pusht_viz_20261211_120000 --state-dist --outcome

By default this writes into a brand-new folder ``<results_dir>/panels_<YYYYMMDD_HHMMSS>/``
(disambiguating with ``_1``, ``_2``, ... if invoked twice within the same second)
so repeated runs never overwrite earlier outputs. For each goal ``i`` and each
present mode (``open_loop``, ``mpc``), the folder receives::

    goal<i>_start.png          start frame (shared across modes)
    goal<i>_goal.png           goal frame (shared across modes)
    goal<i>_<mode>_final.png   final executed frame for <mode>
    goal<i>_<mode>.mp4         executed trajectory video (single panel only)

Panels are clean, borderless RGB frames by default (no dark header bar and no
corner text), ready for papers and slides. Pass ``--headers`` to add an
auto-fitted status/outcome header bar matching kwm/suites/viz.py and
``--labels`` to draw corner labels (``start``, ``goal``, ``final``,
``executed``). For videos only, two composable corner-badge flags are
available (positioned with ``--badge-corner``, default ``bottom-left``):

- ``--state-dist``: live per-frame ``dist <d>`` on every frame (red while
  outside Push-T's success threshold, green once inside it).
- ``--outcome``: final ``SUCCESS`` (green) or ``FAIL`` (red) on the last frame
  and its held frames only.
- Combining ``--state-dist --outcome`` shows live ``dist <d>`` during the
  rollout and composes ``SUCCESS  dist <d>`` / ``FAIL  dist <d>`` in the same
  corner badge on the final frame + held frames.

How frames are obtained (``--source``):

- ``auto`` (default): replays the saved ``goal<i>_<mode>.npz`` episodes via
  ``kwm.suites.episodes.replay`` whenever present, giving exact lossless frames
  with no baked-in text and working even when ``suite.visualize=false``. Falls
  back to cropping existing ``.mp4`` / ``.png`` files when ``.npz`` files are
  absent.
- ``npz``: requires saved ``.npz`` episodes and fails loudly if any are missing.
- ``media``: crops existing ``.mp4`` / ``.png`` outputs directly without
  invoking the Push-T simulator (note: corner labels baked into the original
  media remain visible).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from kwm.progress import log, stage
from kwm.suites.episodes import load_episode, replay

VALID_SUITES = ("viz", "plan")                      # suites whose outputs this script splits
VALID_MODES = ("open_loop", "mpc")                  # planning modes in canonical order
VALID_SOURCES = ("auto", "npz", "media")            # allowed --source values
BADGE_CORNERS = ("bottom-left", "bottom-right", "top-left", "top-right")  # allowed --badge-corner positions

HEADER = 40                                         # px of header bar above a panel (matches kwm/suites/viz.py)
WHITE = (255, 255, 255)                             # RGB text (default)
GREEN = (60, 200, 90)                               # RGB text on success
RED = (230, 70, 70)                                 # RGB text on failure

_GOAL_FILE_RE = re.compile(r"^goal(\d+)_(open_loop|mpc)\.(npz|mp4|png)$")


@dataclass
class SplitResult:
    """Summary of one ``split_panels`` run: where files landed and what was exported."""

    out_dir: Path                                   # output directory created inside results_dir (or --out)
    goals: list[int]                                # sorted goal indices exported
    modes: list[str]                                # planning modes exported, in canonical order
    files: list[Path]                               # sorted paths of all written PNG and MP4 files
    sources: dict[tuple[int, str], str]             # (goal_idx, mode) -> "npz" or "media"


# --------------------------------------------------------------- discovery


def _resolve_results_dir(path: str | Path) -> Path:
    """Accept a results directory or a ``results.json`` / ``config.yaml`` file inside it."""
    p = Path(path)
    if p.is_file() and p.name in ("results.json", "config.yaml"):
        return p.parent
    if p.is_dir():
        return p
    if not p.exists():
        raise FileNotFoundError(f"results folder not found at {p}")
    raise ValueError(f"expected a viz/plan results directory (or its results.json / config.yaml), got file {p}")


def _load_run_metadata(results_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read optional ``results.json`` and ``config.yaml`` from ``results_dir`` and validate the suite."""
    results_data: dict[str, Any] = {}
    res_path = results_dir / "results.json"
    if res_path.is_file():
        loaded = json.loads(res_path.read_text())
        if isinstance(loaded, dict):
            results_data = loaded
            suite = results_data.get("suite")
            if suite is not None and suite not in VALID_SUITES:  # reject rollout/diagnostics folders loudly
                raise ValueError(f"{res_path} is from suite={suite!r}, expected one of {VALID_SUITES}")

    cfg_data: dict[str, Any] = {}
    cfg_path = results_dir / "config.yaml"
    if cfg_path.is_file():
        from omegaconf import OmegaConf              # lazy: keeps import light when only cropping

        loaded_cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
        if isinstance(loaded_cfg, dict):
            cfg_data = loaded_cfg
            cfg_suite = cfg_data.get("suite", {}).get("name") if isinstance(cfg_data.get("suite"), dict) else None
            if cfg_suite is not None and cfg_suite not in VALID_SUITES:
                raise ValueError(f"{cfg_path} is from suite={cfg_suite!r}, expected one of {VALID_SUITES}")

    return results_data, cfg_data


def _discover_entries(results_dir: Path) -> dict[tuple[int, str], dict[str, Path]]:
    """Scan top-level files of ``results_dir`` for ``goal<i>_<mode>.{npz,mp4,png}``."""
    entries: dict[tuple[int, str], dict[str, Path]] = {}
    for child in sorted(results_dir.iterdir()):
        if not child.is_file():                      # never descend into previous panels_<time>/ subfolders
            continue
        m = _GOAL_FILE_RE.match(child.name)
        if m is None:
            continue
        goal_idx, mode, ext = int(m.group(1)), m.group(2), m.group(3)
        entries.setdefault((goal_idx, mode), {})[ext] = child
    return entries


def _goal_metadata(results_data: Mapping[str, Any], goal_idx: int, mode: str) -> dict[str, Any] | None:
    """Look up ``success``, ``state_dist``, and ``env_steps`` for ``(goal_idx, mode)`` in ``results.json``."""
    mode_data = results_data.get(mode)
    if not isinstance(mode_data, Mapping):
        return None
    suite = results_data.get("suite")
    if suite == "viz" or not isinstance(mode_data.get("success"), list):
        if "goal_index" in results_data and int(results_data["goal_index"]) != goal_idx:
            return None
        if "success" in mode_data and "state_dist" in mode_data:
            return {
                "success": bool(mode_data["success"]),
                "state_dist": float(mode_data["state_dist"]),
                "env_steps": mode_data.get("env_steps"),
            }
        return None

    # suite=plan stores parallel per-goal lists indexed by position in goal_indices (or directly by goal_idx).
    goal_indices = results_data.get("goal_indices")
    if isinstance(goal_indices, list):
        try:
            pos = [int(i) for i in goal_indices].index(goal_idx)
        except ValueError:
            return None
    else:
        pos = goal_idx
    succ_list = mode_data.get("success")
    dist_list = mode_data.get("state_dist")
    if not (isinstance(succ_list, list) and isinstance(dist_list, list) and 0 <= pos < len(succ_list) and pos < len(dist_list)):
        return None
    counts = mode_data.get("counts")
    env_steps = counts.get("executed_env_steps_per_goal") if isinstance(counts, Mapping) else None
    return {
        "success": bool(succ_list[pos]),
        "state_dist": float(dist_list[pos]),
        "env_steps": (None if env_steps is None else int(env_steps)),
    }


def _make_output_dir(results_dir: Path, out: str | Path | None = None, prefix: str = "panels",
                     overwrite: bool = False) -> Path:
    """Create a fresh output folder: unique ``<results_dir>/<prefix>_<time>/`` by default so nothing is overwritten."""
    if out is None:
        if not prefix or "/" in prefix or "\\" in prefix or prefix in (".", ".."):
            raise ValueError(f"prefix must be a simple folder name, got {prefix!r}")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = 0
        while True:                                  # atomic mkdir loop guarantees two runs never collide
            name = f"{prefix}_{stamp}" if suffix == 0 else f"{prefix}_{stamp}_{suffix}"
            candidate = results_dir / name
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            except FileExistsError:
                suffix += 1

    target = Path(out)
    if target.exists():
        if not target.is_dir():
            raise FileExistsError(f"output path {target} exists and is not a directory")
        if any(target.iterdir()) and not overwrite:  # refuse to clobber a non-empty folder silently
            raise FileExistsError(
                f"output directory {target} already exists and is not empty; "
                "pass --overwrite, choose a new --out, or omit --out for a timestamped folder"
            )
    target.mkdir(parents=True, exist_ok=True)
    return target


# ---------------------------------------------------------------- drawing


def _scale_frame(frame: np.ndarray, scale: int) -> np.ndarray:
    """Enlarge a (H, W, 3) RGB frame ``scale`` times with nearest-neighbor sampling (matches kwm/suites/viz.py)."""
    if scale == 1:
        return frame.copy()
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def _draw_corner_label(frame: np.ndarray, label: str) -> np.ndarray:
    """Draw a small dark label in the top-left corner of a (H, W, 3) RGB frame without mutating ``frame``."""
    out = frame.copy()                               # never modify the caller's frame in place
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    return out


def _draw_corner_badge(frame: np.ndarray, text: str, color: tuple[int, int, int],
                       corner: str = "bottom-left") -> np.ndarray:
    """Draw a semi-transparent dark corner badge holding ``text`` in ``color`` without mutating ``frame``."""
    if corner not in BADGE_CORNERS:
        raise ValueError(f"badge_corner must be one of {BADGE_CORNERS}; got {corner!r}")
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_ratio = w / 448.0                                  # calibrated for default 448 px panels (224 * 2)
    font_scale = max(0.35, min(0.85, 0.55 * scale_ratio))
    thickness = max(1, round(scale_ratio))
    pad_x = max(6, round(8 * scale_ratio))
    pad_y = max(4, round(6 * scale_ratio))
    margin = max(6, round(10 * scale_ratio))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    max_tw = max(w - 2 * margin - 2 * pad_x, 1)
    if tw > max_tw:                                          # shrink text if needed so small panels never clip
        font_scale = max(0.25, font_scale * (max_tw / tw))
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    box_w = tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y
    if corner.endswith("left"):
        x0, x1 = min(w, margin), min(w, margin + box_w)
    else:
        x1 = max(0, w - margin)
        x0 = max(0, x1 - box_w)
    if corner.startswith("top"):
        y0, y1 = min(h, margin), min(h, margin + box_h)
    else:
        y1 = max(0, h - margin)
        y0 = max(0, y1 - box_h)

    out = frame.copy()                                       # never modify the caller's frame in place
    if x1 > x0 and y1 > y0:                                  # guard against tiny panels where margin exceeds frame size
        alpha = 0.78                                         # dark backing keeps white/green/red legible over the board
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(roi * (1.0 - alpha) + 25.0 * alpha, 0, 255).astype(np.uint8)
        cv2.putText(out, text, (x0 + pad_x, y0 + pad_y + th), font, font_scale, color, thickness, cv2.LINE_AA)
    return out


def _video_badge(
    t: int,
    n_steps: int,
    *,
    show_state_dist: bool,
    show_outcome: bool,
    frame_success: bool,
    frame_dist: float,
    ep_success: bool,
) -> tuple[str, tuple[int, int, int]] | None:
    """Compose the corner badge ``(text, color)`` for video frame ``t``, or ``None`` if no badge applies.

    ``show_state_dist`` draws live ``dist <d>`` on every frame (red while
    outside Push-T's success threshold, green once inside it).
    ``show_outcome`` draws ``SUCCESS`` (green) or ``FAIL`` (red) on the final
    frame ``t == n_steps`` (which is also repeated for ``hold_seconds``). When
    both are enabled, they compose into one badge on the final + held frames.
    """
    final_outcome = show_outcome and t == n_steps
    if not show_state_dist and not final_outcome:
        return None
    if final_outcome and show_state_dist:
        label = "SUCCESS" if ep_success else "FAIL"
        return f"{label}  dist {frame_dist:.1f}", (GREEN if ep_success else RED)
    if final_outcome:
        return ("SUCCESS", GREEN) if ep_success else ("FAIL", RED)
    return f"dist {frame_dist:.1f}", (GREEN if frame_success else RED)


def _with_fitted_header(panel: np.ndarray, text: str, color: tuple[int, int, int] = WHITE) -> np.ndarray:
    """Place a ``HEADER``-px dark bar above one (H, W, 3) RGB panel, scaling text so it never clips."""
    w = panel.shape[1]
    bar = np.full((HEADER, w, 3), 30, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65                                # matches kwm/suites/viz.py
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
    max_w = max(w - 20, 1)                           # 10 px horizontal margin on both sides
    if tw > max_w:                                   # single panels are half as wide as viz's 2-panel videos
        font_scale = max(0.25, font_scale * (max_w / tw))
        (_, th), _ = cv2.getTextSize(text, font, font_scale, 1)
    y = min(HEADER - 6, max(th + 4, (HEADER + th) // 2))
    cv2.putText(bar, text, (10, y), font, font_scale, color, 1, cv2.LINE_AA)
    return np.concatenate([bar, panel], axis=0)


def _outcome_text(success: bool, dist: float) -> str:
    """Format the outcome tag matching ``kwm/suites/viz.py:_outcome``."""
    return f"{'SUCCESS' if success else 'FAIL'}  (state dist {dist:.1f})"


def _format_panel(frame: np.ndarray, *, label: str | None = None, header_text: str | None = None,
                  header_color: tuple[int, int, int] = WHITE) -> np.ndarray:
    """Apply an optional corner label and an optional fitted header bar to a (H, W, 3) RGB frame."""
    img = _draw_corner_label(frame, label) if label is not None else frame
    if header_text is not None:
        img = _with_fitted_header(img, header_text, header_color)
    return img


def _write_png(path: Path, rgb: np.ndarray) -> Path:
    """Write a (H, W, 3) RGB uint8 array to ``path`` as a PNG."""
    ok = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # OpenCV writes BGR
    if not ok:
        raise RuntimeError(f"failed to write image to {path}")
    return path


def _write_mp4(path: Path, frames: np.ndarray, fps: int | Fraction) -> Path:
    """Encode (N, H, W, 3) RGB uint8 frames to ``path`` as H.264 (or MPEG-4 fallback) yuv420p MP4."""
    import av                                        # lazy: only loaded when writing or reading videos

    h, w = int(frames.shape[1]), int(frames.shape[2])
    if h % 2 != 0 or w % 2 != 0:                     # yuv420p requires even width and height
        raise ValueError(f"video frame dimensions must be even for yuv420p, got {w}x{h}")
    codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():               # flush buffered encoder packets
            out.mux(packet)
    return path


def _replan_number(replan_starts: np.ndarray, step: int) -> int:
    """1-based MPC replan index that produced env step ``step`` (``step >= 1``)."""
    return max(1, int(np.searchsorted(replan_starts, step - 1, side="right")))


# -------------------------------------------------------------- exporting


def _export_from_npz(
    npz_path: Path,
    out_dir: Path,
    goal_idx: int,
    mode: str,
    *,
    write_shared: bool,
    scale: int,
    render_size: int | None,
    fps: int,
    hold_seconds: float,
    headers: bool,
    labels: bool,
    state_dist: bool = False,
    outcome: bool = False,
    badge_corner: str = "bottom-left",
) -> list[Path]:
    """Replay one saved ``.npz`` episode and write its clean or annotated single-panel PNGs and MP4."""
    ep = load_episode(npz_path)
    obs, states = replay(ep, goal=False, render_size=render_size)
    raw_frames = obs["visual"]                       # (T + 1, S, S, 3) uint8 RGB: start, then every env step
    goal_state = np.asarray(ep["goal_state"])        # (7,) or (5,) board-unit goal state
    success, dist = bool(ep["success"]), float(ep["state_dist"])
    replan_starts = np.asarray(ep["replan_starts"], dtype=np.int64)
    outcome_str = _outcome_text(success, dist)
    outcome_color = GREEN if success else RED
    prefix = f"goal{goal_idx:02d}"
    written: list[Path] = []

    if write_shared:
        goal_obs, _ = replay(ep, goal=True, render_size=render_size)
        raw_goal = goal_obs["visual"][-1]            # (S, S, 3) uint8 RGB: the goal image
        start_img = _format_panel(
            _scale_frame(raw_frames[0], scale),
            label="start" if labels else None,
            header_text=f"{prefix}  start" if headers else None,
        )
        goal_img = _format_panel(
            _scale_frame(raw_goal, scale),
            label="goal" if labels else None,
            header_text=f"{prefix}  goal" if headers else None,
        )
        written.append(_write_png(out_dir / f"{prefix}_start.png", start_img))
        written.append(_write_png(out_dir / f"{prefix}_goal.png", goal_img))

    final_img = _format_panel(
        _scale_frame(raw_frames[-1], scale),
        label="final" if labels else None,
        header_text=outcome_str if headers else None,
        header_color=outcome_color,
    )
    written.append(_write_png(out_dir / f"{prefix}_{mode}_final.png", final_img))

    eval_state_fn = None
    if state_dist:
        from kwm.envs.pusht import PushTEnv          # lazy: keeps top-level import light

        eval_state_fn = PushTEnv.eval_state

    n_steps = len(raw_frames) - 1                    # env steps executed
    video_frames = []
    for t, raw in enumerate(raw_frames):
        hdr_text: str | None = None
        hdr_color = WHITE
        if headers:
            hdr_text = f"{mode}  step {t}/{n_steps}"
            if mode == "mpc" and t > 0:
                hdr_text += f"  replan {_replan_number(replan_starts, t)}"
            if t == n_steps:                         # outcome shows on the final frame only, matching viz.py
                hdr_text += "  " + outcome_str
                hdr_color = outcome_color
        panel = _scale_frame(raw, scale)
        if labels:
            panel = _draw_corner_label(panel, "executed")
        frame_success, frame_dist = False, dist
        if eval_state_fn is not None:                # live per-frame distance & pass check for --state-dist
            ev = eval_state_fn(goal_state, states[t])
            frame_success, frame_dist = bool(ev["success"]), float(ev["state_dist"])
        badge = _video_badge(
            t, n_steps,
            show_state_dist=state_dist, show_outcome=outcome,
            frame_success=frame_success, frame_dist=frame_dist, ep_success=success,
        )
        if badge is not None:                        # corner badge on the board itself (videos only)
            panel = _draw_corner_badge(panel, badge[0], badge[1], corner=badge_corner)
        if hdr_text is not None:
            panel = _with_fitted_header(panel, hdr_text, hdr_color)
        video_frames.append(panel)
    video = np.stack(video_frames)
    hold = int(round(hold_seconds * fps))            # repeat the last frame so the end state can be seen
    if hold > 0:
        video = np.concatenate([video, np.repeat(video[-1:], hold, axis=0)], axis=0)
    written.append(_write_mp4(out_dir / f"{prefix}_{mode}.mp4", video, fps=fps))
    return written


def _crop_summary_png(png_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a 3-panel summary PNG (``start | final | goal``) and return ``(start, final, goal, header_bar)`` RGB."""
    bgr = cv2.imread(str(png_path))
    if bgr is None:
        raise RuntimeError(f"failed to read image {png_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    panel = h - HEADER                               # square panel side length in pixels
    if panel <= 0 or w != 3 * panel:
        raise ValueError(
            f"{png_path}: expected 3 square panels under a {HEADER}px header "
            f"(width = 3 * (height - {HEADER})), got {w}x{h}"
        )
    body = rgb[HEADER:]
    return body[:, :panel], body[:, panel : 2 * panel], body[:, 2 * panel : 3 * panel], rgb[:HEADER]


def _read_video_panels(mp4_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, Fraction | int]:
    """Decode a 2-panel ``viz``/``plan`` MP4 into ``(executed, goal, header_bars, fps)`` RGB arrays."""
    import av                                        # lazy: only loaded when reading videos

    exec_frames: list[np.ndarray] = []
    header_bars: list[np.ndarray] = []
    goal_frame: np.ndarray | None = None
    fps: Fraction | int = 10
    with av.open(str(mp4_path), "r") as container:
        stream = container.streams.video[0]
        if stream.average_rate is not None and stream.average_rate > 0:
            fps = stream.average_rate
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            h, w = rgb.shape[:2]
            panel = h - HEADER
            if panel <= 0 or w != 2 * panel:
                raise ValueError(
                    f"{mp4_path}: expected 2 square panels under a {HEADER}px header "
                    f"(width = 2 * (height - {HEADER})), got {w}x{h}"
                )
            header_bars.append(rgb[:HEADER, :panel])
            exec_frames.append(rgb[HEADER:, :panel])
            if goal_frame is None:                   # goal panel is static across the whole video
                goal_frame = rgb[HEADER:, panel : 2 * panel]
    if not exec_frames or goal_frame is None:
        raise ValueError(f"{mp4_path}: video contains no frames")
    return np.stack(exec_frames), goal_frame, np.stack(header_bars), fps


def _export_from_media(
    files: Mapping[str, Path],
    out_dir: Path,
    goal_idx: int,
    mode: str,
    *,
    write_shared: bool,
    fps_override: int | None,
    headers: bool,
    goal_meta: Mapping[str, Any] | None,
    per_replan: int,
) -> list[Path]:
    """Crop existing ``goal<i>_<mode>.png`` and/or ``.mp4`` into single-panel files without replaying the env."""
    prefix = f"goal{goal_idx:02d}"
    written: list[Path] = []
    start_panel: np.ndarray | None = None
    final_panel: np.ndarray | None = None
    goal_panel: np.ndarray | None = None
    png_header: np.ndarray | None = None

    if "png" in files:
        start_panel, final_panel, goal_panel, png_header = _crop_summary_png(files["png"])

    if "mp4" in files:
        exec_frames, mp4_goal, mp4_headers, src_fps = _read_video_panels(files["mp4"])
        if start_panel is None:                      # video-only folder: pull start/final/goal from video frames
            start_panel = exec_frames[0]
        if final_panel is None:
            final_panel = exec_frames[-1]
        if goal_panel is None:
            goal_panel = mp4_goal
        if headers:
            if goal_meta is not None and goal_meta.get("env_steps") is not None:
                n_steps = int(goal_meta["env_steps"])
                outcome = _outcome_text(bool(goal_meta["success"]), float(goal_meta["state_dist"]))
                outcome_color = GREEN if goal_meta["success"] else RED
                out_video = []
                for idx, f in enumerate(exec_frames):
                    t = min(idx, n_steps)            # trailing held frames keep the final step count and outcome
                    text = f"{mode}  step {t}/{n_steps}"
                    if mode == "mpc" and t > 0:
                        text += f"  replan {(t - 1) // per_replan + 1}"
                    color = WHITE
                    if t == n_steps:
                        text += "  " + outcome
                        color = outcome_color
                    out_video.append(_with_fitted_header(f, text, color))
                video = np.stack(out_video)
            else:
                video = np.concatenate([mp4_headers, exec_frames], axis=1)
        else:
            video = exec_frames
        written.append(_write_mp4(out_dir / f"{prefix}_{mode}.mp4", video, fps=fps_override or src_fps))

    if write_shared and start_panel is not None and goal_panel is not None:
        start_img = _with_fitted_header(start_panel, f"{prefix}  start") if headers else start_panel
        goal_img = _with_fitted_header(goal_panel, f"{prefix}  goal") if headers else goal_panel
        written.append(_write_png(out_dir / f"{prefix}_start.png", start_img))
        written.append(_write_png(out_dir / f"{prefix}_goal.png", goal_img))

    if final_panel is not None:
        if headers:
            if goal_meta is not None:
                final_img = _with_fitted_header(
                    final_panel,
                    _outcome_text(bool(goal_meta["success"]), float(goal_meta["state_dist"])),
                    GREEN if goal_meta["success"] else RED,
                )
            elif png_header is not None:             # fallback: left slice of original outcome header bar
                final_img = np.concatenate([png_header[:, : final_panel.shape[1]], final_panel], axis=0)
            else:
                final_img = _with_fitted_header(final_panel, f"{prefix}  {mode}  final")
        else:
            final_img = final_panel
        written.append(_write_png(out_dir / f"{prefix}_{mode}_final.png", final_img))

    return written


# ------------------------------------------------------------ public API


def split_panels(
    results_dir: str | Path,
    *,
    out: str | Path | None = None,
    prefix: str = "panels",
    overwrite: bool = False,
    goals: Sequence[int] | None = None,
    modes: Sequence[str] | None = None,
    headers: bool = False,
    labels: bool = False,
    state_dist: bool = False,
    outcome: bool = False,
    badge_corner: str = "bottom-left",
    scale: int | None = None,
    render_size: int | None = None,
    fps: int | None = None,
    hold_seconds: float | None = None,
    source: str = "auto",
) -> SplitResult:
    """Break a ``viz`` or ``plan`` results folder into individual panel PNGs and single-panel MP4s.

    Args:
        results_dir: eval results directory (or ``results.json`` / ``config.yaml`` inside it).
        out: explicit output folder. When ``None`` (default), creates a unique
            timestamped folder ``<results_dir>/<prefix>_<YYYYMMDD_HHMMSS>/``
            so repeated runs never overwrite earlier outputs.
        prefix: folder-name prefix when ``out`` is ``None`` (default ``"panels"``).
        overwrite: allow writing into an existing non-empty ``out`` directory.
        goals: optional subset of goal indices to export (default: all found).
        modes: optional subset of modes (``"open_loop"``, ``"mpc"``; default: all found).
        headers: include the dark status/outcome header bar (default ``False``).
        labels: include corner labels (``start``, ``goal``, ``final``, ``executed``; default ``False``).
        state_dist: overlay live per-frame ``dist <d>`` in a corner of each video
            (red while outside Push-T's success threshold, green once inside it;
            videos only; requires ``.npz`` replay; default ``False``).
        outcome: overlay final ``SUCCESS`` (green) or ``FAIL`` (red) in a corner
            of each video on the last frame and its held frames only (videos only;
            requires ``.npz`` replay; composes cleanly with ``state_dist``;
            default ``False``).
        badge_corner: corner for ``state_dist`` / ``outcome`` video badges:
            ``"bottom-left"`` (default), ``"bottom-right"``, ``"top-left"``,
            or ``"top-right"``.
        scale: nearest-neighbor enlargement factor for ``.npz`` replay
            (default: the run's ``suite.scale``, or ``1`` when ``render_size`` is set).
        render_size: override Push-T render resolution in pixels during ``.npz``
            replay (must be an even integer >= 2, e.g. ``512``).
        fps: video frame rate (default: the run's ``suite.fps``, else ``10``).
        hold_seconds: seconds to hold the last video frame during ``.npz`` replay
            (default: the run's ``suite.hold_seconds``, else ``1.0``).
        source: ``"auto"`` (replay ``.npz`` if present, else crop ``.mp4``/``.png``),
            ``"npz"`` (require ``.npz`` replay), or ``"media"`` (crop existing media).
    """
    # Validate all arguments before creating the output directory so errors never leave an empty folder.
    if source not in VALID_SOURCES:
        raise ValueError(f"source must be one of {VALID_SOURCES}; got {source!r}")
    if badge_corner not in BADGE_CORNERS:
        raise ValueError(f"badge_corner must be one of {BADGE_CORNERS}; got {badge_corner!r}")
    if scale is not None and scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    if render_size is not None and (render_size < 2 or render_size % 2 != 0):
        raise ValueError(f"render_size must be an even integer >= 2, got {render_size}")
    if fps is not None and fps < 1:
        raise ValueError(f"fps must be >= 1, got {fps}")
    if hold_seconds is not None and hold_seconds < 0:
        raise ValueError(f"hold_seconds must be >= 0, got {hold_seconds}")
    if source == "media":
        if state_dist:
            raise ValueError("state_dist overlay requires .npz replay and cannot be used with source='media'")
        if outcome:
            raise ValueError("outcome overlay requires .npz replay and cannot be used with source='media'")
        if render_size is not None:
            raise ValueError("render_size requires .npz replay and cannot be used with source='media'")
        if scale is not None:
            raise ValueError("scale requires .npz replay and cannot be used with source='media'")
        if hold_seconds is not None:
            raise ValueError("hold_seconds requires .npz replay and cannot be used with source='media'")

    res_dir = _resolve_results_dir(results_dir)
    results_data, cfg_data = _load_run_metadata(res_dir)
    entries = _discover_entries(res_dir)
    if not entries:
        raise FileNotFoundError(f"no goal<i>_<mode>.{{npz,mp4,png}} files found in {res_dir}")

    available_goals = sorted({g for g, _ in entries})
    available_modes = [m for m in VALID_MODES if any(mode == m for _, mode in entries)]

    if goals is not None:
        if not goals:
            raise ValueError("goals filter cannot be empty")
        selected_goals = sorted({int(g) for g in goals})
        missing_goals = [g for g in selected_goals if g not in available_goals]
        if missing_goals:
            raise ValueError(f"goal(s) {missing_goals} not found in {res_dir}; available goals: {available_goals}")
    else:
        selected_goals = available_goals

    if modes is not None:
        if not modes:
            raise ValueError("modes filter cannot be empty")
        bad_modes = [m for m in modes if m not in VALID_MODES]
        if bad_modes:
            raise ValueError(f"unknown mode(s) {bad_modes}; expected a subset of {list(VALID_MODES)}")
        selected_modes = [m for m in VALID_MODES if m in modes]
        missing_modes = [m for m in selected_modes if m not in available_modes]
        if missing_modes:
            raise ValueError(f"mode(s) {missing_modes} not found in {res_dir}; available modes: {available_modes}")
    else:
        selected_modes = available_modes

    # Build the ordered work list and check source availability up front.
    work: list[tuple[int, str, str, dict[str, Path]]] = []
    for g in selected_goals:
        for m in selected_modes:
            files = entries.get((g, m))
            if files is None:
                continue
            has_npz = "npz" in files
            has_media = "mp4" in files or "png" in files
            if source == "npz":
                if not has_npz:
                    raise FileNotFoundError(f"source='npz' requested, but goal{g:02d}_{m}.npz is missing in {res_dir}")
                chosen = "npz"
            elif source == "media":
                if not has_media:
                    raise FileNotFoundError(f"source='media' requested, but goal{g:02d}_{m}.{{mp4,png}} are missing in {res_dir}")
                chosen = "media"
            else:
                chosen = "npz" if has_npz else "media"
                if chosen == "media":
                    if state_dist:
                        raise ValueError(f"state_dist overlay requires goal{g:02d}_{m}.npz, which is missing in {res_dir}")
                    if outcome:
                        raise ValueError(f"outcome overlay requires goal{g:02d}_{m}.npz, which is missing in {res_dir}")
                    if render_size is not None:
                        raise ValueError(f"render_size requires goal{g:02d}_{m}.npz, which is missing in {res_dir}")
                    if scale is not None:
                        raise ValueError(f"scale requires goal{g:02d}_{m}.npz, which is missing in {res_dir}")
                    if hold_seconds is not None:
                        raise ValueError(f"hold_seconds requires goal{g:02d}_{m}.npz, which is missing in {res_dir}")
            work.append((g, m, chosen, files))

    if not work:
        raise ValueError(f"no matching (goal, mode) entries for goals={selected_goals}, modes={selected_modes} in {res_dir}")

    # Recover defaults from the run's saved config.yaml / results.json when not explicitly overridden.
    suite_cfg = cfg_data.get("suite", {}) if isinstance(cfg_data.get("suite"), dict) else {}
    suite_settings = results_data.get("suite_settings", {}) if isinstance(results_data.get("suite_settings"), dict) else {}
    model_cfg = cfg_data.get("model", {}) if isinstance(cfg_data.get("model"), dict) else {}
    eff_fps = int(fps if fps is not None else suite_cfg.get("fps", 10))
    eff_hold = float(hold_seconds if hold_seconds is not None else suite_cfg.get("hold_seconds", 1.0))
    if scale is not None:
        eff_scale = int(scale)
    elif render_size is not None:
        eff_scale = 1                                # explicit render_size already sets the target pixel size
    else:
        eff_scale = int(suite_cfg.get("scale", 2))
    chunks_per_replan = int(suite_settings.get("chunks_per_replan", suite_cfg.get("chunks_per_replan", 5)))
    frameskip = int(suite_settings.get("frameskip", model_cfg.get("frameskip", 5)))
    per_replan = max(1, chunks_per_replan * frameskip)

    out_dir = _make_output_dir(res_dir, out=out, prefix=prefix, overwrite=overwrite)
    written: list[Path] = []
    sources_used: dict[tuple[int, str], str] = {}
    shared_done: set[int] = set()                    # write goal<i>_start.png and goal<i>_goal.png once per goal

    with stage(f"[panels] splitting {len(work)} episode(s) across {len(selected_goals)} goal(s) into {out_dir}"):
        for g, m, chosen, files in work:
            write_shared = g not in shared_done
            if chosen == "npz":
                paths = _export_from_npz(
                    files["npz"], out_dir, g, m,
                    write_shared=write_shared, scale=eff_scale, render_size=render_size,
                    fps=eff_fps, hold_seconds=eff_hold, headers=headers, labels=labels,
                    state_dist=state_dist, outcome=outcome, badge_corner=badge_corner,
                )
            else:
                paths = _export_from_media(
                    files, out_dir, g, m,
                    write_shared=write_shared, fps_override=fps, headers=headers,
                    goal_meta=_goal_metadata(results_data, g, m), per_replan=per_replan,
                )
            if write_shared:
                shared_done.add(g)
            written.extend(paths)
            sources_used[(g, m)] = chosen

    written.sort()
    exported_goals = sorted({g for g, _ in sources_used})
    exported_modes = [m for m in VALID_MODES if any(mode == m for _, mode in sources_used)]
    log(f"[panels] wrote {len(written)} files to {out_dir}")
    return SplitResult(
        out_dir=out_dir,
        goals=exported_goals,
        modes=exported_modes,
        files=written,
        sources=sources_used,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m kwm.split_panels``: CLI entry point for splitting ``viz`` / ``plan`` outputs into panels."""
    parser = argparse.ArgumentParser(
        description="Split suite=viz or suite=plan outputs into individual start/goal/final PNGs and single-panel MP4s."
    )
    parser.add_argument("results_dir", help="Eval results folder (or results.json / config.yaml inside it) from suite=viz or suite=plan.")
    parser.add_argument("-o", "--out", default=None, help="Output directory (default: unique <results_dir>/<prefix>_<YYYYMMDD_HHMMSS>/).")
    parser.add_argument("--prefix", default="panels", help="Subfolder prefix inside results_dir when --out is omitted (default: panels).")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing non-empty --out directory.")
    parser.add_argument("--goals", type=int, nargs="+", default=None, help="Only export these goal indices (e.g. --goals 7 42).")
    parser.add_argument("--modes", nargs="+", choices=VALID_MODES, default=None, help="Only export these planning modes.")
    parser.add_argument("--headers", action="store_true", help="Include the dark status/outcome header bar on split panels.")
    parser.add_argument("--labels", action="store_true", help="Include corner labels ('start', 'goal', 'final', 'executed') on split panels.")
    parser.add_argument("--state-dist", action="store_true", help="Overlay live per-frame state distance in a corner of each video (red outside threshold, green inside; requires .npz replay).")
    parser.add_argument("--outcome", action="store_true", help="Overlay final SUCCESS/FAIL in a corner of each video on the last frame + held frames (composes with --state-dist; requires .npz replay).")
    parser.add_argument("--badge-corner", choices=BADGE_CORNERS, default="bottom-left", help="Corner for --state-dist / --outcome video badges (default: bottom-left).")
    parser.add_argument("--scale", type=int, default=None, help="Enlargement factor for .npz replay (default: run's suite.scale, or 1 with --render-size).")
    parser.add_argument("--render-size", type=int, default=None, help="Override Push-T render resolution (even px, e.g. 512) during .npz replay.")
    parser.add_argument("--fps", type=int, default=None, help="Video frame rate (default: run's suite.fps, else 10).")
    parser.add_argument("--hold-seconds", type=float, default=None, help="Seconds to hold the last video frame during .npz replay (0 disables).")
    parser.add_argument("--source", choices=VALID_SOURCES, default="auto", help="Frame source: auto (.npz replay if present, else media crop), npz, or media.")
    args = parser.parse_args(argv)
    split_panels(
        args.results_dir,
        out=args.out,
        prefix=args.prefix,
        overwrite=args.overwrite,
        goals=args.goals,
        modes=args.modes,
        headers=args.headers,
        labels=args.labels,
        state_dist=args.state_dist,
        outcome=args.outcome,
        badge_corner=args.badge_corner,
        scale=args.scale,
        render_size=args.render_size,
        fps=args.fps,
        hold_seconds=args.hold_seconds,
        source=args.source,
    )


if __name__ == "__main__":  # run as `python -m kwm.split_panels`
    main()
